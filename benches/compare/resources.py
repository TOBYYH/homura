"""Deployment size and clean build time.

    python resources.py size [--python PATH] RESULTS_DIR   # from loaded shared libraries
    python resources.py build-time                         # clean release builds of Rust crates
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from run import BINARIES, DEFAULT_PYTHON, HERE, WORK


def tree_size(path):
    total = 0
    for directory, _, files in os.walk(path):
        for name in files:
            file = Path(directory) / name
            if not file.is_symlink():
                total += file.stat().st_size
    return total


def group(path, venv):
    if path.startswith("/opt/rocm"):
        return "system ROCm"
    if path.startswith(f"{venv}/"):
        # By the package's own path: the environment's name may mention ROCm.
        inside = path.split("/site-packages/", 1)[-1].lower()
        rocm = "rocm" in inside and not inside.startswith("torch/")
        return "Python packages: ROCm" if rocm else "Python packages: PyTorch and others"
    return "system"


def size(results, python_path):
    venv = python_path.parents[1]
    libraries = {}
    with open(Path(results) / "results.jsonl") as file:
        for line in file:
            r = json.loads(line)
            libraries.setdefault(r["framework"], set()).update(r.get("libraries", []))
    out = {}
    for framework, paths in libraries.items():
        groups = {}
        for path in {os.path.realpath(p) for p in paths}:
            if os.path.isfile(path):
                name = group(path, os.path.realpath(venv))
                groups[name] = groups.get(name, 0) + os.path.getsize(path)
        entry = {"loaded_libraries": groups}
        if framework in BINARIES:
            entry["program"] = BINARIES[framework].stat().st_size
        else:
            entry["virtual_environment"] = tree_size(venv)
        out[framework] = entry
    print(json.dumps(out, indent=2))


def build_time():
    out = {}
    for name in ("homura", "burn"):
        target = WORK / f"clean-{name}"
        shutil.rmtree(target, ignore_errors=True)
        subprocess.run(["cargo", "fetch", "--locked"], cwd=HERE / name, check=True)
        start = time.monotonic()
        subprocess.run(["cargo", "build", "--release", "--locked", "--target-dir", target],
                       cwd=HERE / name, check=True, capture_output=True)
        out[name] = {"seconds": time.monotonic() - start, "target_bytes": tree_size(target),
                     "jobs": os.cpu_count()}
        shutil.rmtree(target)
    print(json.dumps(out, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    p_size = sub.add_parser("size")
    p_size.add_argument("--python", default=DEFAULT_PYTHON, type=Path)
    p_size.add_argument("results", type=Path)
    sub.add_parser("build-time")
    args = parser.parse_args()
    if args.action == "size":
        size(args.results, args.python)
    else:
        build_time()


if __name__ == "__main__":
    main()
