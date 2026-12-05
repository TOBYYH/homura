"""Writes the weights and inputs that all three programs load (needs torch and torchvision).

    python gen_data.py OUT_DIR

Names and layouts are PyTorch's (linear weights are [out, in]); the Rust programs map them.
"""

import sys
from pathlib import Path

import torch
import torchvision
from safetensors.torch import save_file

from llama_shapes import FFN, HIDDEN, HEAD_DIM, MAX_SEQ

POOL = 60_000_000


def resnet(depth):
    torch.manual_seed(depth)
    model = getattr(torchvision.models, f"resnet{depth}")()
    data = {k: v.contiguous() for k, v in model.state_dict().items()}
    data["input"] = torch.randn(32, 3, 224, 224)
    data["target"] = torch.randint(0, 1000, (32,))
    return data


def llama():
    torch.manual_seed(7)
    data = {}
    for name in ("q", "k", "v", "o"):
        data[f"{name}.weight"] = torch.randn(HIDDEN, HIDDEN) * 0.02
    data["gate.weight"] = torch.randn(FFN, HIDDEN) * 0.02
    data["up.weight"] = torch.randn(FFN, HIDDEN) * 0.02
    data["down.weight"] = torch.randn(HIDDEN, FFN) * 0.02
    data["norm1.weight"] = torch.ones(HIDDEN)
    data["norm2.weight"] = torch.ones(HIDDEN)
    # Rotary embedding, transformers' layout: the angles of the first half repeated.
    inv = 1.0 / 10000.0 ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM)
    freqs = torch.outer(torch.arange(MAX_SEQ).float(), inv)
    angles = torch.cat((freqs, freqs), dim=-1)
    data["cos"], data["sin"] = angles.cos(), angles.sin()
    data["input"] = torch.randn(1, MAX_SEQ, HIDDEN)
    data["target"] = torch.randn(1, MAX_SEQ, HIDDEN)
    return data


def mlp():
    torch.manual_seed(1)
    nn = torch.nn
    model = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                          nn.Linear(512, 10))
    data = dict(model.state_dict())
    data["input"] = torch.randn(128, 784)
    data["target"] = torch.randint(0, 10, (128,))
    return data


def cnn():
    torch.manual_seed(2)
    nn = torch.nn
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))
    data = {k: v.contiguous() for k, v in model.state_dict().items()}
    data["input"] = torch.randn(64, 3, 32, 32)
    data["target"] = torch.randint(0, 10, (64,))
    return data


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    pool = torch.randn(POOL, generator=torch.Generator().manual_seed(3))
    for name, make in [("resnet18", lambda: resnet(18)), ("resnet50", lambda: resnet(50)),
                       ("llama", llama), ("mlp", mlp), ("cnn", cnn),
                       ("pool", lambda: {"pool": pool})]:
        save_file(make(), str(out / f"{name}.safetensors"))
        print(name, (out / f"{name}.safetensors").stat().st_size >> 20, "MiB")


if __name__ == "__main__":
    main()
