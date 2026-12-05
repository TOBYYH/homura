"""Builds and runs the comparison; see README.md.

    python run.py build
    python run.py data
    python run.py run [--suites inference,training] [--frameworks homura,torch,burn]
                      [--rounds 3] [--only PATTERN] [--out DIR]

Each case of the inference, training, newshape and startup suites runs in its own process; the
gemm and conv suites run one process per dtype. The order of the programs rotates between
rounds. While a process runs, its VRAM, the board's VRAM, temperature and power are sampled.
"""

import argparse
import datetime
import fnmatch
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import cases as case_lists

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "target" / "bench-compare"
DATA = WORK / "data"
BINARIES = {
    "homura": WORK / "homura" / "release" / "homura-compare",
    "burn": WORK / "burn" / "release" / "burn-compare",
}
DEFAULT_PYTHON = Path.home() / ".venvs" / "homura-bench-rocm" / "bin" / "python"
SUITES = ["inference", "training", "newshape", "gemm", "conv", "startup"]


def build():
    for name in ("homura", "burn"):
        # From the crate's directory, so that its .cargo/config.toml applies.
        subprocess.run(["cargo", "build", "--release", "--locked", "--target-dir", WORK / name],
                       cwd=HERE / name, check=True)


class Gpu:
    """The sysfs files of the first AMD GPU."""

    def __init__(self):
        nodes = Path("/sys/class/kfd/kfd/topology/nodes")
        ids = [int((n / "gpu_id").read_text()) for n in sorted(nodes.iterdir())]
        self.kfd_id = next(i for i in ids if i != 0)
        card = next(c for c in sorted(Path("/sys/class/drm").glob("card[0-9]"))
                    if (c / "device/vendor").read_text().strip() == "0x1002")
        self.device = card / "device"
        self.hwmon = next((self.device / "hwmon").iterdir())

    @staticmethod
    def read(path, default=0):
        try:
            return int(path.read_text())
        except (OSError, ValueError):
            return default

    def vram_used(self):
        return self.read(self.device / "mem_info_vram_used")

    def process_vram(self, pid):
        return self.read(Path(f"/sys/class/kfd/kfd/proc/{pid}/vram_{self.kfd_id}"))

    def junction_celsius(self):
        return self.read(self.hwmon / "temp2_input") / 1000

    def power_watts(self):
        return self.read(self.hwmon / "power1_average") / 1e6

    def power_cap_watts(self):
        return self.read(self.hwmon / "power1_cap") / 1e6


class Monitor(threading.Thread):
    def __init__(self, gpu, pid):
        super().__init__(daemon=True)
        self.gpu, self.pid = gpu, pid
        self.done = threading.Event()
        self.baseline = gpu.vram_used()
        self.process_peak = self.board_peak = 0
        self.temperatures, self.powers = [], []

    def run(self):
        tick = 0
        while not self.done.wait(0.01):
            self.process_peak = max(self.process_peak, self.gpu.process_vram(self.pid))
            self.board_peak = max(self.board_peak, self.gpu.vram_used() - self.baseline)
            if tick % 20 == 0:
                self.temperatures.append(self.gpu.junction_celsius())
                self.powers.append(self.gpu.power_watts())
            tick += 1

    def report(self):
        self.done.set()
        self.join()
        return {
            "vram_process_peak": self.process_peak,
            "vram_board_delta_peak": self.board_peak,
            "junction_max_c": max(self.temperatures, default=None),
            "power_mean_w": (sum(self.powers) / len(self.powers)) if self.powers else None,
        }


def environment(cache):
    """The process environment, with every on-disk cache under `cache`."""
    env = dict(os.environ)
    for variable, name in [
        ("XDG_CACHE_HOME", "xdg"), ("AMD_COMGR_CACHE_DIR", "comgr"),
        ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("MIOPEN_USER_DB_PATH", "miopen-db"), ("MIOPEN_CUSTOM_CACHE_DIR", "miopen"),
    ]:
        env[variable] = str(cache / name)
    env["TRITON_DEFAULT_FP_FUSION"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def command(args, framework, variant, names, first_only):
    if framework == "torch":
        program = [args.python, HERE / "torch_bench.py"]
    else:
        program = [BINARIES[framework]]
    out = ["taskset", "-c", args.cpus, *program, "--data", DATA, "--variant", variant,
           "--cases", ",".join(names), "--warmup", str(args.warmup), "--iters", str(args.iters)]
    return out + (["--first-only"] if first_only else [])


def cool_down(gpu, limit):
    while gpu.junction_celsius() > limit:
        time.sleep(5)


def run_process(args, gpu, framework, variant, names, cache, log, first_only=False):
    """Runs one process and returns one record per case."""
    cache.mkdir(parents=True, exist_ok=True)
    if framework == "burn":
        # Burn's cache directory (autotune results) comes from the working directory's cubecl.toml.
        (cache / "cubecl.toml").write_text(
            f'[environment]\npath = {{ directory = "{cache / "burn"}" }}\n')
    cool_down(gpu, args.max_temp)
    results, marker = [], None
    with open(log, "w") as errors:
        start = time.monotonic()
        process = subprocess.Popen(
            command(args, framework, variant, names, first_only), cwd=cache,
            env=environment(cache), stdout=subprocess.PIPE, stderr=errors, text=True)
        monitor = Monitor(gpu, process.pid)
        monitor.start()

        def arm_timeout():
            timer = threading.Timer(args.timeout, process.kill)
            timer.start()
            return timer

        timeout = arm_timeout()
        for line in process.stdout:
            if line.startswith("FIRST_RESULT"):
                marker = marker or (time.monotonic() - start) * 1e3
                timeout.cancel()
                timeout = arm_timeout()
            elif line.startswith("RESULT "):
                results.append(json.loads(line[len("RESULT "):]))
                timeout.cancel()
                timeout = arm_timeout()
            else:
                errors.write(line)
        code = process.wait()
        timeout.cancel()
        wall = (time.monotonic() - start) * 1e3
    measured = monitor.report()
    done = {r["case"] for r in results}
    for name in names:
        if name not in done:
            results.append({"framework": framework, "variant": variant, "case": name,
                            "status": "error",
                            "error": f"the process ended with {code} before this case; {log}"})
    for record in results:
        record["process"] = {**measured, "cases": len(names), "exit": code,
                             "wall_ms": wall, "first_result_wall_ms": marker}
    return results


def describe(args, gpu):
    def output(*command):
        try:
            return subprocess.run(command, capture_output=True, text=True, cwd=ROOT,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as error:
            return f"unavailable: {error}"

    return {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "commit": output("git", "rev-parse", "HEAD"),
        "dirty": output("git", "status", "--porcelain", "--untracked-files=no"),
        "kernel": platform.release(),
        "cpu_affinity": args.cpus,
        "power_cap_w": gpu.power_cap_watts(),
        "rustc": output("rustc", "--version"),
        "hipconfig": output("hipconfig", "--version"),
        "hipcc": output("hipcc", "--version"),
        "rocm_path": output("hipconfig", "--rocmpath"),
        "python": output(str(args.python), "--version"),
        "triton_default_fp_fusion": "1",
        "iters": args.iters, "warmup": args.warmup, "rounds": args.rounds,
    }


def jobs_of(suite):
    """The suite's processes, each a list of cases."""
    if suite in ("gemm", "conv"):
        make = getattr(case_lists, suite)
        return [make(t) for t in ("f32", "f16", "bf16")]
    names = {"inference": case_lists.inference, "training": case_lists.training,
             "newshape": case_lists.newshape, "startup": lambda: case_lists.STARTUP}[suite]()
    return [[n] for n in names]


def run(args):
    gpu = Gpu()
    out = Path(args.out or WORK / "results" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps(describe(args, gpu), indent=2) + "\n")
    frameworks = args.frameworks.split(",")
    entries = [(f, v) for f in frameworks for v in case_lists.VARIANTS[f]
               if args.variants is None or v in args.variants.split(",")]
    warm = WORK / "cache" / "warm"
    for suite in args.suites.split(","):
        # Round -1 fills the on-disk caches (autotune, compiled kernels) and isn't summarized.
        # The startup and newshape suites measure with empty caches instead.
        for round_ in range(0 if suite in ("startup", "newshape") else -1, args.rounds):
            for index, names in enumerate(jobs_of(suite)):
                names = [n for n in names if fnmatch.fnmatch(n, args.only)]
                shift = round_ % len(entries)
                for framework, variant in entries[shift:] + entries[:shift]:
                    selected = [n for n in names
                                if case_lists.applies(framework, variant, n)]
                    # channels_last and sdpa say nothing new about the other suites.
                    if not selected or (suite == "startup" and variant.endswith(("-cl", "-sdpa",
                                                                                 "sdpa"))):
                        continue
                    stem = f"{suite}-{framework}-{variant}-{index}-r{round_}"
                    print(f"[{time.strftime('%H:%M:%S')}] {stem} {selected[0]}"
                          + (f" +{len(selected) - 1}" if len(selected) > 1 else ""), flush=True)
                    if suite == "startup":
                        records = []
                        cache = WORK / "cache" / "startup" / framework / variant
                        shutil.rmtree(cache, ignore_errors=True)
                        for caches in ("cold", "warm"):
                            part = run_process(args, gpu, framework, variant, selected, cache,
                                               out / "logs" / f"{stem}-{caches}.log", True)
                            for record in part:
                                record["caches"] = caches
                            records += part
                    else:
                        cache = warm / framework / variant
                        if suite == "newshape":
                            # A shape is only new if no earlier process compiled or tuned it.
                            cache = WORK / "cache" / "newshape" / framework / variant
                            shutil.rmtree(cache, ignore_errors=True)
                        records = run_process(args, gpu, framework, variant, selected, cache,
                                              out / "logs" / f"{stem}.log")
                    with open(out / "results.jsonl", "a") as file:
                        for record in records:
                            record.update(suite=suite, round=round_)
                            file.write(json.dumps(record) + "\n")
                            if record["status"] != "ok":
                                print(f"    {record['case']}: {record['error'][:200]}")
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("build")
    p_data = sub.add_parser("data")
    p_data.add_argument("--python", default=DEFAULT_PYTHON, type=Path)
    p = sub.add_parser("run")
    p.add_argument("--suites", default=",".join(SUITES))
    p.add_argument("--frameworks", default="homura,torch,burn")
    p.add_argument("--variants", help="only these variants")
    p.add_argument("--only", default="*", help="a shell pattern of case names")
    p.add_argument("--rounds", type=int, default=3,
                   help="measured rounds, after one that fills the caches")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--cpus", default="0-7")
    p.add_argument("--max-temp", type=float, default=92.0)
    # torch.compile takes about 6 minutes on the decoder layer's second new length.
    p.add_argument("--timeout", type=float, default=900.0, help="seconds per case")
    p.add_argument("--python", default=DEFAULT_PYTHON, type=Path)
    p.add_argument("--out")
    args = parser.parse_args()
    if args.action == "build":
        build()
    elif args.action == "data":
        subprocess.run([args.python, HERE / "gen_data.py", DATA], check=True)
    else:
        run(args)


if __name__ == "__main__":
    sys.exit(main())
