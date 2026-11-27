#!/usr/bin/env python3
"""Checks that every GPU kernel launch in csrc/ goes through hmr::launch (csrc/kernel.hpp).

Direct `<<<...>>>` syntax and `hipLaunchKernelGGL(...)` calls bypass `hmr::pad_grid`, which
pads grids out of the ROCm 10.2 / gfx1201 dispatch-size slow window (k * 65536 - 4096,
k * 65536 + 6144]. Only the single `hipLaunchKernelGGL` inside `hmr::launch` in csrc/kernel.hpp
is permitted (csrc/tests/fake_hip/ is excluded as the host-only test stub).

Run with --self-test to verify the scanner's comment/string stripping and violation detection.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSRC = ROOT / "csrc"
SOURCE_EXTS = {".hip", ".hpp", ".h", ".cpp", ".cc", ".cu"}
LAUNCH_RE = re.compile(r"<<<|\bhipLaunchKernelGGL\b")
LAUNCH_FN_RE = re.compile(r"\bvoid\s+launch\s*\(")


def strip_cpp(text: str) -> str:
    """Replaces C/C++ comments and string/char literals with spaces, preserving line numbers."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        # Line comment.
        if c == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Block comment.
        if c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            continue
        # Raw string literal R"delim(...)delim".
        if c == "R" and nxt == '"' and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            j = i + 2
            while j < n and text[j] not in '(" \t\r\n':
                j += 1
            if j < n and text[j] == "(":
                delim = text[i + 2 : j]
                end_seq = f"){delim}\""
                k = text.find(end_seq, j + 1)
                end = n if k < 0 else k + len(end_seq)
                for ch in text[i:end]:
                    out.append("\n" if ch == "\n" else " ")
                i = end
                continue
        # Regular string or char literal.
        if c in ('"', "'"):
            quote = c
            out.append(" ")
            i += 1
            while i < n:
                ch = text[i]
                if ch == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if text[i + 1] == "\n" else " ")
                    i += 2
                    continue
                out.append("\n" if ch == "\n" else " ")
                i += 1
                if ch == quote:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_launch_body_lines(stripped: str) -> set[int]:
    """Returns 1-based line numbers belonging to `inline void launch(...) { ... }`."""
    m = LAUNCH_FN_RE.search(stripped)
    if not m:
        return set()
    brace = stripped.find("{", m.end())
    if brace < 0:
        return set()
    depth = 0
    end = brace
    for i in range(brace, len(stripped)):
        if stripped[i] == "{":
            depth += 1
        elif stripped[i] == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    start_line = stripped.count("\n", 0, brace) + 1
    end_line = stripped.count("\n", 0, end) + 1
    return set(range(start_line, end_line + 1))


def scan_text(rel_path: str, text: str, allow_launch_wrapper: bool = False) -> list[str]:
    """Returns a list of violation strings for one source file."""
    stripped = strip_cpp(text)
    allowed_lines = find_launch_body_lines(stripped) if allow_launch_wrapper else set()
    violations: list[str] = []
    allowed_hits = 0
    for lineno, line in enumerate(stripped.splitlines(), 1):
        for m in LAUNCH_RE.finditer(line):
            tok = m.group(0)
            if allow_launch_wrapper and tok == "hipLaunchKernelGGL" and lineno in allowed_lines:
                allowed_hits += 1
                continue
            violations.append(f"{rel_path}:{lineno}: direct kernel launch `{tok}` (use hmr::launch)")
    if allow_launch_wrapper and allowed_hits != 1:
        violations.append(
            f"{rel_path}: expected exactly 1 hipLaunchKernelGGL inside hmr::launch, found {allowed_hits}"
        )
    return violations


def scan_tree(csrc_dir: Path) -> list[str]:
    violations: list[str] = []
    fake_hip = (csrc_dir / "tests" / "fake_hip").resolve()
    files = sorted(
        p
        for p in csrc_dir.rglob("*")
        if p.is_file()
        and p.suffix in SOURCE_EXTS
        and not p.resolve().is_relative_to(fake_hip)
    )
    kernel_hpp_seen = False
    for path in files:
        rel = path.relative_to(csrc_dir.parent).as_posix()
        is_kernel_hpp = path.resolve() == (csrc_dir / "kernel.hpp").resolve()
        if is_kernel_hpp:
            kernel_hpp_seen = True
        violations.extend(scan_text(rel, path.read_text(encoding="utf-8"), is_kernel_hpp))
    if not kernel_hpp_seen:
        violations.append("csrc/kernel.hpp: not found")
    return violations


def self_test() -> int:
    cases = [
        (
            "comments and strings ignored",
            '/* k<<<1,1>>>(); hipLaunchKernelGGL(k); */\n// k<<<1,1>>>();\nconst char *s = "<<< hipLaunchKernelGGL";\nconst char *r = R"x(k<<<1,1>>>();)x";\n',
            False,
            0,
        ),
        (
            "chevron launch caught",
            "void f() { my_kernel<<<grid, block, 0, s>>>(a); }\n",
            False,
            1,
        ),
        (
            "hipLaunchKernelGGL caught",
            "void f() { hipLaunchKernelGGL(k, g, b, 0, s, a); }\n",
            False,
            1,
        ),
        (
            "valid wrapper accepted",
            "template <class K> inline void launch(K k) {\n    hipLaunchKernelGGL(k, g, b, 0, s);\n}\n",
            True,
            0,
        ),
        (
            "extra launch outside wrapper in kernel.hpp caught",
            "template <class K> inline void launch(K k) {\n    hipLaunchKernelGGL(k, g, b, 0, s);\n}\nvoid bad() { k<<<1, 1>>>(); }\n",
            True,
            1,
        ),
        (
            "chevron inside wrapper rejected",
            "template <class K> inline void launch(K k) {\n    k<<<1, 1>>>();\n}\n",
            True,
            2,  # chevron violation + missing hipLaunchKernelGGL count
        ),
        (
            "non-launch shift operators ignored",
            "int x = a << b; int y = (1 << 16);\n",
            False,
            0,
        ),
    ]
    failed = 0
    for name, src, allow, expected in cases:
        got = scan_text("test.hip", src, allow_launch_wrapper=allow)
        if len(got) != expected:
            print(f"FAIL self-test ({name}): expected {expected} violations, got {len(got)}: {got}")
            failed += 1
    if failed:
        return 1
    print(f"ok   self-test ({len(cases)} cases)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run internal unit tests and exit")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    violations = scan_tree(CSRC)
    if violations:
        for v in violations:
            print(f"FAIL {v}")
        return 1
    print("ok   all csrc/ kernel launches go through hmr::launch")
    return 0


if __name__ == "__main__":
    sys.exit(main())
