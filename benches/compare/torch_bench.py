"""The PyTorch program of the comparison.

    python torch_bench.py --data DIR --variant VARIANT --cases A,B,... [--warmup N] [--iters N]
                          [--first-only]

Prints `FIRST_RESULT` after the first synchronized result and one `RESULT {json}` line per case.
Variants: eager, compile, each optionally with `-sdpa` (Llama) or `-cl` (channels_last).
"""

import argparse
import json
import math
import os
import re
import statistics
import time
import traceback

import torch
import torch.nn.functional as F
import torchvision
from safetensors.torch import load_file

from llama_shapes import EPS, FFN, HEAD_DIM, HEADS, HIDDEN

DEV = torch.device("cuda")
DTYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}


def sync():
    torch.cuda.synchronize()


def sample(t):
    """64 evenly spaced elements, in logical order."""
    t = t.detach().reshape(-1)
    n = t.numel()
    index = torch.tensor([i * (n - 1) // 63 for i in range(64)], device=t.device)
    return t[index].float().cpu().tolist()


class Job:
    """One case: `run` does one unit of work and returns its result."""

    def __init__(self, run, train=False, cold=False, shapes=None):
        self.run, self.train, self.cold, self.shapes = run, train, cold, shapes


class Context:
    def __init__(self, args):
        self.data_dir = args.data
        self.compile = args.variant.startswith("compile")
        self.sdpa = args.variant.endswith("-sdpa")
        self.channels_last = args.variant.endswith("-cl")
        self.files = {}

    def load(self, name):
        if name not in self.files:
            self.files[name] = load_file(f"{self.data_dir}/{name}.safetensors")
        return self.files[name]

    def maybe_compile(self, f):
        return torch.compile(f) if self.compile else f


def optimizer(kind, params, dtype):
    if kind == "sgd":
        return torch.optim.SGD(params, lr=0.01, momentum=0.9, fused=True)
    eps = 1e-8 if dtype == torch.float32 else 1e-4
    return torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=eps, weight_decay=0.01,
                             fused=True)


def train_job(ctx, model, kind, dtype, x, target, loss_fn):
    opt = optimizer(kind, model.parameters(), dtype)
    forward = ctx.maybe_compile(model)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(forward(x), target)
        loss.backward()
        opt.step()
        return loss

    return Job(step, train=True)


def vision_model(ctx, name, dtype, batch):
    data = ctx.load(name)
    nn = torch.nn
    if name.startswith("resnet"):
        model = getattr(torchvision.models, name)()
    elif name == "mlp":
        model = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                              nn.Linear(512, 10))
    else:
        model = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))
    model.load_state_dict({k: v for k, v in data.items() if k not in ("input", "target")})
    model = model.to(DEV, dtype)
    x = data["input"][:batch].to(DEV, dtype)
    target = data["target"][:batch].to(DEV)
    if ctx.channels_last:
        model = model.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    return model, x, target


class Llama(torch.nn.Module):
    """One pre-norm decoder layer with rotary embedding and SwiGLU, without a KV cache."""

    def __init__(self, data, dtype, sdpa):
        super().__init__()
        self.sdpa = sdpa
        for name in ("q", "k", "v", "o", "gate", "up", "down", "norm1", "norm2"):
            w = data[f"{name}.weight"].to(DEV, dtype)
            setattr(self, name, torch.nn.Parameter(w))
        self.register_buffer("cos", data["cos"].to(DEV, dtype))
        self.register_buffer("sin", data["sin"].to(DEV, dtype))

    def forward(self, x):
        b, s, _ = x.shape
        h = F.rms_norm(x, (HIDDEN,), self.norm1, EPS)
        q, k, v = (F.linear(h, w).view(b, s, HEADS, HEAD_DIM).transpose(1, 2)
                   for w in (self.q, self.k, self.v))
        cos, sin = self.cos[:s], self.sin[:s]
        half = HEAD_DIM // 2
        q = q * cos + torch.cat((-q[..., half:], q[..., :half]), -1) * sin
        k = k * cos + torch.cat((-k[..., half:], k[..., :half]), -1) * sin
        if self.sdpa:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=s > 1)
        else:
            scores = q.matmul(k.transpose(-1, -2)) * (1.0 / math.sqrt(HEAD_DIM))
            if s > 1:
                mask = torch.full((s, s), float("-inf"), dtype=x.dtype, device=x.device)
                scores = scores + mask.triu(1)
            a = scores.softmax(-1).matmul(v)
        x = x + F.linear(a.transpose(1, 2).reshape(b, s, HIDDEN), self.o)
        h = F.rms_norm(x, (HIDDEN,), self.norm2, EPS)
        return x + F.linear(F.silu(F.linear(h, self.gate)) * F.linear(h, self.up), self.down)


def llama_model(ctx, dtype):
    data = ctx.load("llama")
    assert data["gate.weight"].shape == (FFN, HIDDEN)
    return Llama(data, dtype, ctx.sdpa), data


def inference_job(forward, x):
    def run():
        with torch.inference_mode():
            return forward(x)

    return Job(run)


def pool_tensor(ctx, offset, shape, dtype):
    n = math.prod(shape)
    return ctx.load("pool")["pool"][offset:offset + n].reshape(shape).to(DEV, dtype)


def build(ctx, case):
    parts = case.split("_")
    kind = parts[0]
    if kind.startswith("resnet") and parts[1] == "infer":
        dtype, batch = DTYPES[parts[2]], int(parts[3][1:])
        model, x, _ = vision_model(ctx, kind, dtype, batch)
        model.eval()
        return inference_job(ctx.maybe_compile(model), x)
    if kind in ("resnet50", "mlp", "cnn") and parts[1] == "train":
        opt, dtype, batch = parts[2], DTYPES[parts[3]], int(parts[4][1:])
        model, x, target = vision_model(ctx, kind, dtype, batch)
        model.train()
        return train_job(ctx, model, opt, dtype, x, target, F.cross_entropy)
    if kind == "llama":
        dtype, seq = DTYPES[parts[2]], int(parts[3][1:])
        model, data = llama_model(ctx, dtype)
        x = data["input"][:, :seq].to(DEV, dtype)
        if parts[1] == "infer":
            return inference_job(ctx.maybe_compile(model), x)
        target = data["target"][:, :seq].to(DEV, dtype)
        x.requires_grad_(False)

        def loss(out, target):
            return F.mse_loss(out, target) * HIDDEN  # see README.md

        return train_job(ctx, model, "adamw", dtype, x, target, loss)
    if kind == "newshape":
        dtype = DTYPES[parts[2]]
        if parts[1] == "resnet18":
            model, x, _ = vision_model(ctx, "resnet18", dtype, 32)
            model.eval()
            inputs = [x[:b] for b in (8, 1, 2, 3, 5, 7, 12, 16)]
        else:
            model, data = llama_model(ctx, dtype)
            x = data["input"].to(DEV, dtype)
            inputs = [x[:, :s] for s in (128, 1, 17, 64, 129, 200, 256, 384)]
        forward = ctx.maybe_compile(model)
        fmt = torch.channels_last if ctx.channels_last and inputs[0].ndim == 4 else torch.contiguous_format
        jobs = [inference_job(forward, v.contiguous(memory_format=fmt)) for v in inputs]
        return Job(jobs[0].run, shapes=jobs[1:])
    if kind == "gemm":
        dtype, trans = DTYPES[parts[1]], parts[2]
        m, n, k = map(int, parts[3].split("x"))
        batch = [int(parts[4][1:])] if len(parts) > 4 else []
        ta, tb = trans[0] == "t", trans[1] == "t"
        a = pool_tensor(ctx, 0, batch + ([k, m] if ta else [m, k]), dtype)
        b = pool_tensor(ctx, 7919, batch + ([n, k] if tb else [k, n]), dtype)
        if ta:
            a = a.mT
        if tb:
            b = b.mT

        def run():
            return a.matmul(b)

        return Job(run, cold=True)
    if kind == "conv":
        dtype = DTYPES[parts[1]]
        i, o, k, s, p, g, h, batch = (int(re.sub(r"^[a-z]", "", v)) for v in parts[2:])
        x = pool_tensor(ctx, 0, [batch, i, h, h], dtype)
        w = pool_tensor(ctx, 7919, [o, i // g, k, k], dtype)

        def run():
            return F.conv2d(x, w, None, s, p, 1, g)

        return Job(run)
    raise ValueError(f"unknown case {case}")


def timed(run):
    sync()
    start = time.perf_counter()
    result = run()
    sync()
    return (time.perf_counter() - start) * 1e3, result


def summary(samples):
    s = sorted(samples)
    n = len(s)
    return {"median": statistics.median(s), "p25": s[n // 4], "p75": s[3 * n // 4],
            "min": s[0], "max": s[-1]}


def measure(job, args, evict):
    out = {}
    first_ms, result = timed(job.run)
    print("FIRST_RESULT", flush=True)
    out["first_ms"] = first_ms
    if job.train:
        out["losses"] = [result.item()]
    else:
        out["check"] = sample(result)
    del result
    if args.first_only:
        return out
    if job.shapes is not None:
        for _ in range(args.warmup):
            job.run()
        out["new_shape_ms"] = [timed(shape.run)[0] for shape in job.shapes]
        return out
    for _ in range(args.warmup):
        result = job.run()
        if job.train and len(out["losses"]) < 3:
            out["losses"].append(result.item())
    result = None
    out["latency_ms"] = summary([timed(job.run)[0] for _ in range(args.iters)])
    burst = (args.iters + 2) // 3
    # An untimed burst first: back-to-back submission reaches states that single runs don't.
    for _ in range(burst):
        result = job.run()
    sync()
    bursts = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(burst):
            result = job.run()
        sync()
        bursts.append((time.perf_counter() - start) * 1e3 / burst)
    out["pipelined_ms"] = statistics.median(bursts)
    if job.cold:
        cold = []
        for _ in range(args.iters):
            evict.sum()
            cold.append(timed(job.run)[0])
        out["cold_ms"] = summary(cold)
    if job.train:
        out["final_loss"] = result.item()
    return out


def config(ctx):
    try:
        import triton
        triton_version = triton.__version__
    except ImportError:
        triton_version = None
    return {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "triton": triton_version,
        "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(0),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "triton_default_fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
        "compile": ctx.compile,
        "sdpa": ctx.sdpa,
        "channels_last": ctx.channels_last,
        "optimizer": "fused=True",
    }


def libraries():
    with open("/proc/self/maps") as maps:
        return sorted({line.split()[-1] for line in maps if ".so" in line.split()[-1]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--variant", default="eager")
    parser.add_argument("--cases", required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--first-only", action="store_true")
    args = parser.parse_args()
    assert args.warmup >= 2, "the losses of three steps are recorded"

    # Strict F32 against the other two: no TF32 and no reduced-precision matmul.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch._dynamo.config.suppress_errors = False

    ctx = Context(args)
    sync()
    evict = None
    for case in args.cases.split(","):
        out = {"framework": "torch", "variant": args.variant, "case": case}
        try:
            job = build(ctx, case)
            if job.cold and evict is None:
                evict = torch.zeros(64 << 20, device=DEV)
            torch.cuda.reset_peak_memory_stats()
            sync()
            out.update(measure(job, args, evict))
            out["status"] = "ok"
            out["memory"] = {"allocated_peak": torch.cuda.max_memory_allocated(),
                             "reserved_peak": torch.cuda.max_memory_reserved()}
        except Exception as error:  # recorded as the case's result
            traceback.print_exc()
            out["status"] = "error"
            out["error"] = f"{type(error).__name__}: {error}"[:2000]
        job = None
        out["config"] = config(ctx)
        out["libraries"] = libraries()
        print("RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
