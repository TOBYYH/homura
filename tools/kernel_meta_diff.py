#!/usr/bin/env python3
"""Compares AMDGPU kernel metadata and ISA load/wait stats across two directories of `.o` files.

Unbundles the `hip-amdgcn-amd-amdhsa--<arch>` device code object from each `.hip_fatbin`
section, extracts AMDGPU HSA metadata (`readelf --notes`) for every kernel (VGPR, SGPR,
VGPR/SGPR spills, scratch bytes, LDS bytes, gfx12 wave32 occupancy), and optionally diffs
per-kernel ISA load/wait counts (`llvm-objdump -d`).

Use `--match-base` when comparing pre- vs post-refactor objects whose kernel parameter lists
changed (matches on the demangled name without the parameter list). Under `--fail-on-regression`,
unbundle errors, empty kernel coverage, unmatched files/kernels (unless `--allow-unmatched`),
and `--match-base` key collisions fail the gate instead of passing silently.

`--known FILE` lists reviewed occupancy drops, one per line (`#` starts a comment):
`<file> <occ_a> <occ_b> <vgpr_a> <vgpr_b> <mangled kernel name>`. A drop is known only when
the file, the name and both occupancies match a line and the candidate uses at most the listed
VGPRs; it is then reported but not counted as a regression. A listed drop that no longer
occurs fails `--fail-on-regression`, so the list stays exact.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def find_tool(names: list[str]) -> str:
    for n in names:
        if os.path.isabs(n) and os.access(n, os.X_OK):
            return n
        for d in os.environ.get("PATH", "").split(os.pathsep):
            cand = os.path.join(d, n)
            if os.access(cand, os.X_OK):
                return cand
    raise SystemExit(f"none of {names} found")


def inspect_fatbin_section(obj: Path, readelf: str) -> tuple[bool, bool]:
    """Returns `(is_valid_elf, has_hip_fatbin)` for an object file."""
    r = subprocess.run(
        [readelf, "-S", str(obj)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    if r.returncode != 0:
        return False, False
    return True, ".hip_fatbin" in r.stdout


def unbundle_device_elf(
    obj: Path, tmp_dir: Path, objcopy: str, bundler: str, arch: str
) -> Path | None:
    fatbin = tmp_dir / f"{obj.stem}.fatbin"
    dev = tmp_dir / f"{obj.stem}.dev.o"
    r = subprocess.run(
        [objcopy, f"--dump-section=.hip_fatbin={fatbin}", str(obj)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if r.returncode != 0 or not fatbin.exists() or fatbin.stat().st_size == 0:
        return None
    target = f"hip-amdgcn-amd-amdhsa--{arch}"
    r = subprocess.run(
        [
            bundler,
            "--type=o",
            f"--targets={target}",
            f"--input={fatbin}",
            f"--output={dev}",
            "--unbundle",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if r.returncode != 0 or not dev.exists() or dev.stat().st_size == 0:
        return None
    return dev


def parse_kernels(dev_elf: Path, readelf: str) -> dict[str, dict[str, int]]:
    out = subprocess.check_output(
        [readelf, "--notes", str(dev_elf)], text=True, stderr=subprocess.DEVNULL
    )
    kernels: dict[str, dict[str, int]] = {}
    cur: dict[str, int | str] = {}

    def flush() -> None:
        if "name" in cur:
            name = str(cur.pop("name"))
            kernels[name] = {k: int(v) for k, v in cur.items()}
        cur.clear()

    for line in out.splitlines():
        s = line.strip()
        if s.startswith("- .agpr_count:") or s.startswith("- .args:"):
            flush()
        if ".symbol:" in s:
            cur["name"] = s.split(".symbol:")[1].strip().strip("'\"")
        elif ".vgpr_count:" in s:
            cur["vgpr"] = int(s.split(":")[1].strip())
        elif ".sgpr_count:" in s:
            cur["sgpr"] = int(s.split(":")[1].strip())
        elif ".vgpr_spill_count:" in s:
            cur["vspill"] = int(s.split(":")[1].strip())
        elif ".sgpr_spill_count:" in s:
            cur["sspill"] = int(s.split(":")[1].strip())
        elif ".private_segment_fixed_size:" in s:
            cur["scratch"] = int(s.split(":")[1].strip())
        elif ".group_segment_fixed_size:" in s:
            cur["lds"] = int(s.split(":")[1].strip())
        elif ".max_flat_workgroup_size:" in s:
            cur["max_wg"] = int(s.split(":")[1].strip())
    flush()
    return kernels


def occupancy_gfx12(vgpr: int, lds: int, wg: int) -> int:
    # gfx1201 wave32: 1536 VGPRs/SIMD, gran=24, max 16 waves/SIMD; 64 KiB LDS per CU (2 SIMDs).
    vgran = ((max(vgpr, 1) + 23) // 24) * 24
    v_waves = min(16, 1536 // vgran)
    if lds > 0 and wg > 0:
        waves_per_wg = max(1, (wg + 31) // 32)
        wgs_per_cu = 65536 // lds
        lds_waves = (wgs_per_cu * waves_per_wg) // 2
        return min(v_waves, max(1, lds_waves))
    return v_waves


def parse_isa(dev_elf: Path, objdump: str) -> dict[str, tuple[int, int, int]]:
    out = subprocess.check_output(
        [objdump, "-d", str(dev_elf)], text=True, stderr=subprocess.DEVNULL
    )
    stats: dict[str, tuple[int, int, int]] = {}
    cur: str | None = None
    insns = loads = waits = 0
    for line in out.splitlines():
        if line.endswith(">:") and "<" in line:
            if cur is not None:
                stats[cur] = (insns, loads, waits)
            cur = line.split("<", 1)[1].rsplit(">:", 1)[0]
            insns = loads = waits = 0
        elif cur is not None and "\t" in line:
            parts = line.split("\t")
            if len(parts) >= 2:
                op = parts[1].strip().split()[0] if parts[1].strip() else ""
                if not op or op.startswith("."):
                    continue
                insns += 1
                if op.startswith(("global_load", "buffer_load", "flat_load")):
                    loads += 1
                elif op.startswith(("s_wait_loadcnt", "s_waitcnt")):
                    waits += 1
    if cur is not None:
        stats[cur] = (insns, loads, waits)
    return stats


def strip_param_list(dem: str) -> str:
    depth = 0
    for i in range(len(dem) - 1, -1, -1):
        if dem[i] == ")":
            depth += 1
        elif dem[i] == "(":
            depth -= 1
            if depth == 0:
                return dem[:i].strip()
    return dem


def demangle_base(sym: str, cxxfilt: str) -> str:
    s = sym[:-3] if sym.endswith(".kd") else sym
    dem = subprocess.check_output([cxxfilt, s], text=True).strip()
    return strip_param_list(dem)


def rekey_by_base(d: dict, cxxfilt: str) -> tuple[dict, list[str]]:
    if not d:
        return {}, []
    syms = list(d.keys())
    stripped = [s[:-3] if s.endswith(".kd") else s for s in syms]
    out = subprocess.check_output([cxxfilt], input="\n".join(stripped) + "\n", text=True)
    demangled = out.splitlines()
    res: dict = {}
    collisions: list[str] = []
    for sym, dem in zip(syms, demangled):
        base = strip_param_list(dem)
        if base in res:
            collisions.append(base)
        res[base] = d[sym]
    return res, collisions


def parse_known(path: Path) -> dict[tuple[str, str], tuple[int, int, int, int]]:
    """Reviewed occupancy drops of `--known`: (file, kernel) -> (occ_a, occ_b, vgpr_a, vgpr_b)."""
    known = {}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        f = line.split()
        if len(f) != 6:
            raise SystemExit(f"{path}:{n}: expected 6 fields, got {len(f)}")
        known[(f[0], f[5])] = tuple(int(v) for v in f[1:5])
    return known


def is_known(known: dict, fname: str, name: str, oa: int, ob: int, vb: int) -> bool:
    k = known.get((fname, name))
    return k is not None and k[0] == oa and k[1] == ob and vb <= k[3]


def self_test() -> int:
    rocm_llvm = "/opt/rocm/llvm/bin"
    cxxfilt = find_tool([f"{rocm_llvm}/llvm-cxxfilt", "c++filt"])
    script = Path(__file__).resolve()

    # 1. Two matching files with no .hip_fatbin (empty coverage) must fail --fail-on-regression.
    with tempfile.TemporaryDirectory() as td:
        da = Path(td) / "a"
        db = Path(td) / "b"
        da.mkdir()
        db.mkdir()
        (da / "dummy.o").write_bytes(b"not an elf")
        (db / "dummy.o").write_bytes(b"not an elf")
        r = subprocess.run(
            [sys.executable, str(script), str(da), str(db), "--fail-on-regression"],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            print(f"FAIL self-test (empty/non-ELF): expected non-zero, got 0:\n{r.stdout}")
            return 1
        if "coverage/unbundle errors" not in r.stdout and "no kernels compared" not in r.stdout:
            print(f"FAIL self-test (empty/non-ELF): missing coverage diagnostic:\n{r.stdout}")
            return 1

    # 2. One-sided file mismatch must be reported and fail --fail-on-regression.
    with tempfile.TemporaryDirectory() as td:
        da = Path(td) / "a"
        db = Path(td) / "b"
        da.mkdir()
        db.mkdir()
        (da / "extra.o").write_bytes(b"")
        (da / "common.o").write_bytes(b"")
        (db / "common.o").write_bytes(b"")
        r = subprocess.run(
            [sys.executable, str(script), str(da), str(db), "--fail-on-regression"],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0 or "only-a: 1" not in r.stdout:
            print(f"FAIL self-test (one-sided file): rc={r.returncode}\n{r.stdout}")
            return 1

    # 3. rekey_by_base detects collisions when two overloads collapse to the same base name.
    # _Z3fooi = foo(int), _Z3foof = foo(float)
    _, collisions = rekey_by_base({"_Z3fooi": 1, "_Z3foof": 2}, cxxfilt)
    if collisions != ["foo"]:
        print(f"FAIL self-test (rekey collision): expected ['foo'], got {collisions}")
        return 1

    # 4. --known: an exact entry matches; another occupancy, more VGPRs or another file don't.
    with tempfile.TemporaryDirectory() as td:
        kf = Path(td) / "known.txt"
        kf.write_text("# reviewed\nx.o 12 10 119 137 _Z1kv  # comment\n")
        known = parse_known(kf)
        checks = [
            (is_known(known, "x.o", "_Z1kv", 12, 10, 137), True),
            (is_known(known, "x.o", "_Z1kv", 12, 10, 136), True),
            (is_known(known, "x.o", "_Z1kv", 12, 10, 138), False),
            (is_known(known, "x.o", "_Z1kv", 12, 9, 137), False),
            (is_known(known, "y.o", "_Z1kv", 12, 10, 137), False),
        ]
        if [c for c, _ in checks] != [e for _, e in checks]:
            print(f"FAIL self-test (known): {checks}")
            return 1

    print("ok   self-test (4 cases)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dir_a", type=Path, nargs="?", help="Baseline directory of .o files (e.g. ROCm 10.1)")
    ap.add_argument("dir_b", type=Path, nargs="?", help="Candidate directory of .o files (e.g. ROCm 10.2)")
    ap.add_argument("--arch", default="gfx1201", help="Target offload architecture (default: gfx1201)")
    ap.add_argument("--isa", action="store_true", help="Also diff per-kernel ISA load/wait counts")
    ap.add_argument(
        "--match-base",
        action="store_true",
        help="Match kernels by demangled name without parameters (for pre vs post refactor diffs)",
    )
    ap.add_argument(
        "--allow-unmatched",
        action="store_true",
        help="Do not fail --fail-on-regression on files or kernels present on only one side",
    )
    ap.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit 1 on occupancy drop, new VGPR spill, scratch increase, unbundle/coverage error, or unmatched items",
    )
    ap.add_argument(
        "--known",
        type=Path,
        help="Reviewed occupancy drops that are reported but not counted (see the module docstring)",
    )
    ap.add_argument("--self-test", action="store_true", help="Run internal self-tests and exit")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if args.dir_a is None or args.dir_b is None:
        ap.error("dir_a and dir_b are required unless --self-test is given")

    rocm_llvm = "/opt/rocm/llvm/bin"
    readelf = find_tool([f"{rocm_llvm}/llvm-readelf", "llvm-readelf"])
    objdump = find_tool([f"{rocm_llvm}/llvm-objdump", "llvm-objdump"])
    objcopy = find_tool([f"{rocm_llvm}/llvm-objcopy", "llvm-objcopy"])
    bundler = find_tool([f"{rocm_llvm}/clang-offload-bundler", "clang-offload-bundler"])
    cxxfilt = find_tool([f"{rocm_llvm}/llvm-cxxfilt", "c++filt"])

    files_a = {p.name: p for p in sorted(args.dir_a.glob("*.o"))}
    files_b = {p.name: p for p in sorted(args.dir_b.glob("*.o"))}
    only_a_files = sorted(set(files_a) - set(files_b))
    only_b_files = sorted(set(files_b) - set(files_a))
    common_files = sorted(set(files_a) & set(files_b))
    if not common_files:
        print(f"no common .o files between {args.dir_a} and {args.dir_b}", file=sys.stderr)
        return 2

    total_kernels = 0
    device_files = 0
    host_only_files: list[str] = []
    coverage_errors: list[str] = []
    only_a_kernels: list[str] = []
    only_b_kernels: list[str] = []
    base_collisions: list[str] = []
    occ_drops: list[str] = []
    known = parse_known(args.known) if args.known else {}
    known_seen: set[tuple[str, str]] = set()
    known_drops: list[str] = []
    new_vspills: list[str] = []
    scratch_up: list[str] = []
    vgpr_deltas: list[tuple[int, str]] = []
    isa_diffs: list[str] = []

    with tempfile.TemporaryDirectory() as td:
        tmp_a = Path(td) / "a"
        tmp_b = Path(td) / "b"
        tmp_a.mkdir()
        tmp_b.mkdir()
        for fname in common_files:
            valid_a, has_a = inspect_fatbin_section(files_a[fname], readelf)
            valid_b, has_b = inspect_fatbin_section(files_b[fname], readelf)
            if not valid_a or not valid_b:
                bad = [side for side, ok in (("a", valid_a), ("b", valid_b)) if not ok]
                coverage_errors.append(f"{fname}: invalid ELF on side {','.join(bad)}")
                continue
            if not has_a and not has_b:
                host_only_files.append(fname)
                continue
            if has_a != has_b:
                present = "a" if has_a else "b"
                coverage_errors.append(f"{fname}: .hip_fatbin present only on side {present}")
                continue

            da = unbundle_device_elf(files_a[fname], tmp_a, objcopy, bundler, args.arch)
            db = unbundle_device_elf(files_b[fname], tmp_b, objcopy, bundler, args.arch)
            if da is None or db is None:
                bad = [side for side, dev in (("a", da), ("b", db)) if dev is None]
                coverage_errors.append(
                    f"{fname}: failed to unbundle {args.arch} on side {','.join(bad)}"
                )
                continue

            device_files += 1
            ka = parse_kernels(da, readelf)
            kb = parse_kernels(db, readelf)
            if not ka and not kb:
                coverage_errors.append(f"{fname}: device code object has 0 kernels on both sides")
                continue
            if args.match_base:
                ka, ca = rekey_by_base(ka, cxxfilt)
                kb, cb = rekey_by_base(kb, cxxfilt)
                for c in ca:
                    base_collisions.append(f"{fname} (a): duplicate base name {c[:90]}")
                for c in cb:
                    base_collisions.append(f"{fname} (b): duplicate base name {c[:90]}")
            for name in sorted(set(ka) - set(kb)):
                only_a_kernels.append(f"{fname}:{name[:90]}")
            for name in sorted(set(kb) - set(ka)):
                only_b_kernels.append(f"{fname}:{name[:90]}")
            for name in sorted(set(ka) & set(kb)):
                total_kernels += 1
                a, b = ka[name], kb[name]
                oa = occupancy_gfx12(a.get("vgpr", 0), a.get("lds", 0), a.get("max_wg", 0))
                ob = occupancy_gfx12(b.get("vgpr", 0), b.get("lds", 0), b.get("max_wg", 0))
                short = f"{fname}:{name[:90]}"
                if ob < oa and is_known(known, fname, name, oa, ob, b.get("vgpr", 0)):
                    known_seen.add((fname, name))
                    known_drops.append(
                        f"{short} occ {oa}->{ob} (vgpr {a.get('vgpr',0)}->{b.get('vgpr',0)})"
                    )
                elif ob < oa:
                    occ_drops.append(
                        f"{short} occ {oa}->{ob} (vgpr {a.get('vgpr',0)}->{b.get('vgpr',0)})"
                    )
                if b.get("vspill", 0) > a.get("vspill", 0):
                    new_vspills.append(
                        f"{short} vspill {a.get('vspill',0)}->{b.get('vspill',0)}"
                    )
                if b.get("scratch", 0) > a.get("scratch", 0):
                    scratch_up.append(
                        f"{short} scratch {a.get('scratch',0)}->{b.get('scratch',0)}"
                    )
                dv = b.get("vgpr", 0) - a.get("vgpr", 0)
                if dv != 0:
                    vgpr_deltas.append(
                        (dv, f"{short} vgpr {a.get('vgpr',0)}->{b.get('vgpr',0)} occ {oa}->{ob}")
                    )

            if args.isa:
                ia = parse_isa(da, objdump)
                ib = parse_isa(db, objdump)
                if args.match_base:
                    ia, _ = rekey_by_base(ia, cxxfilt)
                    ib, _ = rekey_by_base(ib, cxxfilt)
                for name in sorted(set(ia) & set(ib)):
                    na, la, wa = ia[name]
                    nb, lb, wb = ib[name]
                    if lb > la or wb > wa:
                        isa_diffs.append(
                            f"{fname}:{name[:80]} insns {na}->{nb} loads {la}->{lb} waits {wa}->{wb}"
                        )

    print(
        f"files: {len(common_files)} ({device_files} device, {len(host_only_files)} host-only), "
        f"only-a: {len(only_a_files)}, only-b: {len(only_b_files)}, "
        f"kernels compared: {total_kernels}"
    )
    print(
        f"occupancy drops: {len(occ_drops)}, new VGPR spills: {len(new_vspills)}, "
        f"scratch increases: {len(scratch_up)}"
    )
    print(
        f"coverage/unbundle errors: {len(coverage_errors)}, "
        f"unmatched kernels: {len(only_a_kernels)} only-a / {len(only_b_kernels)} only-b, "
        f"base collisions: {len(base_collisions)}"
    )
    stale_known = sorted(set(known) - known_seen)
    if args.known:
        print(f"known occupancy drops: {len(known_drops)} of {len(known)} listed, stale: {len(stale_known)}")
    for line in occ_drops + new_vspills + scratch_up:
        print(f"  REGRESSION: {line}")
    for line in known_drops:
        print(f"  KNOWN: {line}")
    for f, n in stale_known:
        print(f"  STALE KNOWN: {f}:{n[:90]} (listed in --known, not a drop any more)")
    for line in coverage_errors + base_collisions:
        print(f"  COVERAGE ERROR: {line}")
    for line in only_a_files[:10]:
        print(f"  ONLY-A FILE: {line}")
    for line in only_b_files[:10]:
        print(f"  ONLY-B FILE: {line}")
    for line in only_a_kernels[:10]:
        print(f"  ONLY-A KERNEL: {line}")
    for line in only_b_kernels[:10]:
        print(f"  ONLY-B KERNEL: {line}")
    if vgpr_deltas:
        print(f"VGPR changes ({len(vgpr_deltas)} kernels; top 10 by |delta|):")
        for _, line in sorted(vgpr_deltas, key=lambda x: -abs(x[0]))[:10]:
            print(f"  {line}")
    if args.isa:
        print(f"ISA load/wait increases: {len(isa_diffs)}")
        for line in isa_diffs[:25]:
            print(f"  {line}")

    if args.fail_on_regression:
        failed = bool(
            occ_drops or new_vspills or scratch_up or coverage_errors or base_collisions or stale_known
        )
        if total_kernels == 0:
            print("  COVERAGE ERROR: no kernels compared")
            failed = True
        if not args.allow_unmatched and (
            only_a_files or only_b_files or only_a_kernels or only_b_kernels
        ):
            failed = True
        if failed:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
