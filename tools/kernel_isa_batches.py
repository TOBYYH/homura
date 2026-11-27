#!/usr/bin/env python3
"""Compares the vector-load batches and wait counts of every kernel loop across two `.o` dirs.

For each kernel of the gfx1201 device code (unbundled as in `tools/kernel_meta_diff.py`), finds
its innermost loops (backward branches containing no other loop, as rocm-exp
`tools/isa_stats.py` finds loops) and records each loop's `(batch_sizes, wait_counts)` of
vector-memory loads (`global_load*`, `buffer_load*`, `flat_load*`) issued between waits on them
(`s_wait_loadcnt`, or `s_waitcnt` with a `vmcnt`). Per kernel it keeps both the 3-tuple aggregate
`(loads, batches, largest)` (invariant to unrolling, sensitive to batch splitting like 2403732) and
the sorted multiset of per-loop `(batch_sizes, wait_counts)` sequences so reordering or wait-count
changes are distinguished from exact matches.

    tools/kernel_isa_batches.py DIR_A DIR_B [--arch gfx1201] [--show N] [--show-wait-diff]
                                            [--filter REGEX] [--self-test]

Kernels are matched by mangled name (compare builds of the same source). Each kernel with loads
in its innermost loops is classified:
  split          loads per batch fell by more than 25%, or the largest batch shrank
  merged         loads per batch rose by more than 25%
  unroll         loads per batch within 25%, a different number of loads (unrolling)
  wait_or_order  same aggregate `(loads, batches, largest)`, but batch order or wait counts differ
  exact          same aggregate and same per-loop `(batch_sizes, wait_counts)` multiset
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kernel_meta_diff import find_tool, inspect_fatbin_section, unbundle_device_elf  # noqa: E402

LOAD = re.compile(r"^(global|buffer|flat)_load")
WAIT_LOAD = re.compile(r"^s_wait_loadcnt(?:_dscnt)?$")
VMCNT = re.compile(r"vmcnt\((\d+)\)")

AggSig = tuple[int, int, int]
LoopDetail = tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
KernelSig = tuple[AggSig, LoopDetail]


def disassemble(dev_elf: Path, objdump: str) -> dict[str, list[tuple[int, str, str]]]:
    """Per function symbol: (address, mnemonic, text) of each instruction, with branch targets
    resolved to absolute addresses as text "-> 0x...". """
    out = subprocess.check_output([objdump, "-d", "--no-show-raw-insn", str(dev_elf)], text=True)
    funcs: dict[str, list[tuple[int, str, str]]] = {}
    cur: list[tuple[int, str, str]] | None = None
    base = 0
    for line in out.splitlines():
        m = re.match(r"^([0-9a-fA-F]+) <(.+)>:$", line)
        if m:
            base = int(m.group(1), 16)
            cur = funcs.setdefault(m.group(2), [])
            continue
        if cur is None:
            continue
        m = re.match(r"^\s*(\S.*?)\s*//\s*([0-9A-Fa-f]+):", line)
        if not m:
            continue
        text, addr = m.group(1), int(m.group(2), 16)
        t = re.search(r"<([^>+]+)\+0x([0-9a-f]+)>\s*$", line)
        if t:
            text += f" -> {base + int(t.group(2), 16) if t.group(1) in funcs else -1:#x}"
        cur.append((addr, text.split()[0], text))
    return funcs


def loops(insts: list[tuple[int, str, str]]) -> list[tuple[int, int]]:
    spans = []
    for addr, mn, text in insts:
        if not mn.startswith(("s_cbranch", "s_branch")):
            continue
        t = re.search(r"-> (0x[0-9a-f]+)$", text)
        if t:
            target = int(t.group(1), 16)
            if 0 <= target <= addr:
                spans.append((target, addr))
    return sorted(set(spans))


def signature(body: list[tuple[int, str, str]]) -> tuple:
    """(batch sizes, wait counts left in flight, loads, instructions) of one loop body."""
    batches: list[int] = []
    waits: list[int] = []
    run = 0
    for _, mn, text in body:
        if LOAD.match(mn):
            run += 1
            continue
        n = None
        if WAIT_LOAD.match(mn):
            parts = text.split()
            n = int(parts[1], 0) if len(parts) > 1 else 0
        elif mn == "s_waitcnt":
            v = VMCNT.search(text)
            n = int(v.group(1)) if v else None
        if n is not None:
            if run:
                batches.append(run)
                run = 0
            waits.append(n)
    if run:
        batches.append(run)
    return tuple(batches), tuple(waits), sum(batches), len(body)


def kernel_sigs(dev_elf: Path, objdump: str) -> dict[str, KernelSig]:
    """Per kernel: ((loads, batches, largest), sorted per-loop (batches, waits))."""
    sigs: dict[str, KernelSig] = {}
    for name, insts in disassemble(dev_elf, objdump).items():
        spans = loops(insts)
        inner = [
            (lo, hi)
            for lo, hi in spans
            if not any((l2, h2) != (lo, hi) and lo <= l2 and h2 <= hi for l2, h2 in spans)
        ]
        loads = batches = largest = 0
        detail: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        for lo, hi in inner:
            b, w, n, _ = signature([x for x in insts if lo <= x[0] <= hi])
            if n:
                detail.append((b, w))
            loads += n
            batches += len(b)
            largest = max([largest, *b])
        if insts:
            sigs[name] = ((loads, batches, largest), tuple(sorted(detail)))
    return sigs


def classify(a: KernelSig, b: KernelSig) -> str:
    (la, ba, ma), da = a
    (lb, bb, mb), db = b
    if (la, ba, ma) == (lb, bb, mb):
        return "exact" if da == db else "wait_or_order"
    ra = la / ba if ba else 0.0
    rb = lb / bb if bb else 0.0
    if rb < 0.75 * ra or mb < ma:
        return "split"
    if rb > 1.25 * ra:
        return "merged"
    return "unroll"


def self_test() -> int:
    a: KernelSig = ((6, 3, 3), (((3, 1, 2), (0, 0, 0)),))
    b_exact: KernelSig = ((6, 3, 3), (((3, 1, 2), (0, 0, 0)),))
    b_reorder: KernelSig = ((6, 3, 3), (((3, 2, 1), (0, 0, 0)),))
    b_wait: KernelSig = ((6, 3, 3), (((3, 1, 2), (2, 2, 0)),))
    b_split: KernelSig = ((6, 3, 2), (((2, 2, 2), (0, 0, 0)),))
    checks = [
        ("exact", classify(a, b_exact), "exact"),
        ("reordered batches", classify(a, b_reorder), "wait_or_order"),
        ("changed wait counts", classify(a, b_wait), "wait_or_order"),
        ("shrunk largest batch", classify(a, b_split), "split"),
    ]
    for label, got, want in checks:
        if got != want:
            print(f"FAIL self-test ({label}): got {got!r}, want {want!r}")
            return 1
    print(f"ok   self-test ({len(checks)} cases)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir_a", type=Path, nargs="?")
    ap.add_argument("dir_b", type=Path, nargs="?")
    ap.add_argument("--arch", default="gfx1201")
    ap.add_argument("--show", type=int, default=40, help="differing kernels to print (default 40)")
    ap.add_argument(
        "--show-wait-diff",
        action="store_true",
        help="Also print kernels classified as wait_or_order with per-loop (batches, waits)",
    )
    ap.add_argument("--filter", default=None, help="Only inspect .o files matching this regex")
    ap.add_argument("--self-test", action="store_true", help="Run internal self-tests and exit")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if args.dir_a is None or args.dir_b is None:
        ap.error("dir_a and dir_b are required unless --self-test is given")

    llvm = "/opt/rocm/llvm/bin"
    readelf = find_tool([f"{llvm}/llvm-readelf", "llvm-readelf"])
    objdump = find_tool([f"{llvm}/llvm-objdump", "llvm-objdump"])
    objcopy = find_tool([f"{llvm}/llvm-objcopy", "llvm-objcopy"])
    bundler = find_tool([f"{llvm}/clang-offload-bundler", "clang-offload-bundler"])
    cxxfilt = find_tool([f"{llvm}/llvm-cxxfilt", "c++filt"])

    fa = {p.name for p in args.dir_a.glob("*.o")}
    fb = {p.name for p in args.dir_b.glob("*.o")}
    if args.filter:
        rx = re.compile(args.filter)
        fa = {f for f in fa if rx.search(f)}
        fb = {f for f in fb if rx.search(f)}
    only_a_files = sorted(fa - fb)
    only_b_files = sorted(fb - fa)
    files = sorted(fa & fb)
    if not files:
        print(f"no common .o files between {args.dir_a} and {args.dir_b}", file=sys.stderr)
        return 2

    counts = {"kernels": 0, "with loads in loops": 0, "host_only": 0}
    kinds: dict[str, int] = {}
    diffs: list[str] = []
    coverage_errors: list[str] = []
    unmatched_kernels = [0, 0]
    with tempfile.TemporaryDirectory() as td:
        for f in files:
            va, ha = inspect_fatbin_section(args.dir_a / f, readelf)
            vb, hb = inspect_fatbin_section(args.dir_b / f, readelf)
            if not va or not vb:
                coverage_errors.append(f"{f}: invalid ELF")
                continue
            if not ha and not hb:
                counts["host_only"] += 1
                continue
            if ha != hb:
                coverage_errors.append(f"{f}: .hip_fatbin only on one side")
                continue
            sa: dict[str, KernelSig] = {}
            sb: dict[str, KernelSig] = {}
            ok = True
            for side, d, out in (("a", args.dir_a, sa), ("b", args.dir_b, sb)):
                sub = Path(td) / side / f
                sub.mkdir(parents=True)
                dev = unbundle_device_elf(d / f, sub, objcopy, bundler, args.arch)
                if dev is None:
                    coverage_errors.append(f"{f}: failed to unbundle {args.arch} on side {side}")
                    ok = False
                else:
                    out.update(kernel_sigs(dev, objdump))
            if not ok:
                continue
            unmatched_kernels[0] += len(set(sa) - set(sb))
            unmatched_kernels[1] += len(set(sb) - set(sa))
            for name in sorted(set(sa) & set(sb)):
                a, b = sa[name], sb[name]
                counts["kernels"] += 1
                if not (a[0][0] or b[0][0]):
                    continue
                counts["with loads in loops"] += 1
                k = classify(a, b)
                kinds[k] = kinds.get(k, 0) + 1
                if k in ("split", "merged") or (args.show_wait_diff and k == "wait_or_order"):
                    demangled = subprocess.run(
                        [cxxfilt, name], capture_output=True, text=True
                    ).stdout.strip()
                    if k == "wait_or_order":
                        diffs.append(f"{k:13s} {f}: {demangled[:100]}: {a[1]} -> {b[1]}")
                    else:
                        diffs.append(f"{k:13s} {f}: {demangled[:100]}: loads/batches/largest {a[0]} -> {b[0]}")

    print(
        f"files {len(files)} ({counts['host_only']} host-only, only-a {len(only_a_files)}, only-b {len(only_b_files)}), "
        f"kernels {counts['kernels']} ({counts['with loads in loops']} with loads in innermost loops)"
    )
    print(
        f"coverage/unbundle errors: {len(coverage_errors)}, "
        f"unmatched kernels: {unmatched_kernels[0]} only-a / {unmatched_kernels[1]} only-b"
    )
    print("kernels: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    for err in coverage_errors:
        print("  COVERAGE ERROR: " + err)
    for line in diffs[: args.show]:
        print("  " + line)
    if len(diffs) > args.show:
        print(f"  ... {len(diffs) - args.show} more")
    return 1 if coverage_errors or counts["kernels"] == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
