#!/usr/bin/env python3
"""Checks that every GPU kernel launch in csrc/ goes through a pad_grid wrapper.

Direct `<<<...>>>` syntax and `hipLaunchKernelGGL` / `hipModuleLaunchKernel` /
`hipExtModuleLaunchKernel` / `hipLaunchKernel` calls bypass `hmr::pad_grid`, which pads grids out
of the ROCm 10.2 / gfx1201 dispatch-size slow window (k * 65536 - 4096, k * 65536 + 6144].
Only two wrapper calls are permitted (csrc/tests/fake_hip/ is excluded as the host-only stub):
  - the single `hipLaunchKernelGGL` inside `hmr::launch` in csrc/kernel.hpp;
  - the single `hipModuleLaunchKernel` inside `hmr_jit_launch` in csrc/jit.hip.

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
LAUNCH_RE = re.compile(
    r"<<<|\b(?:hipLaunchKernelGGL|hipModuleLaunchKernel|hipExtModuleLaunchKernel|hipLaunchKernel)\b"
)
LAUNCH_FN_RE = re.compile(r"\bvoid\s+launch\s*\(")
JIT_LAUNCH_FN_RE = re.compile(r"\bhmr_status\s+hmr_jit_launch\s*\(")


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


def find_fn_body_lines(stripped: str, fn_re: re.Pattern[str]) -> set[int]:
    """Returns 1-based line numbers belonging to the body of the first match of `fn_re`."""
    m = fn_re.search(stripped)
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


def scan_text(
    rel_path: str,
    text: str,
    allowed_wrapper: tuple[re.Pattern[str], str, str] | None = None,
) -> list[str]:
    """Returns a list of violation strings for one source file.

    `allowed_wrapper`, when set, is `(fn_re, allowed_token, wrapper_label)`.
    """
    stripped = strip_cpp(text)
    allowed_lines = find_fn_body_lines(stripped, allowed_wrapper[0]) if allowed_wrapper else set()
    allowed_tok = allowed_wrapper[1] if allowed_wrapper else None
    violations: list[str] = []
    allowed_hits = 0
    for lineno, line in enumerate(stripped.splitlines(), 1):
        for m in LAUNCH_RE.finditer(line):
            tok = m.group(0)
            if allowed_wrapper and tok == allowed_tok and lineno in allowed_lines:
                allowed_hits += 1
                continue
            violations.append(
                f"{rel_path}:{lineno}: direct kernel launch `{tok}` (use hmr::launch or hmr_jit_launch)"
            )
    if allowed_wrapper and allowed_hits != 1:
        _, tok, label = allowed_wrapper
        violations.append(
            f"{rel_path}: expected exactly 1 {tok} inside {label}, found {allowed_hits}"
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
    kernel_hpp = (csrc_dir / "kernel.hpp").resolve()
    jit_hip = (csrc_dir / "jit.hip").resolve()
    kernel_hpp_seen = False
    jit_hip_seen = False
    for path in files:
        rel = path.relative_to(csrc_dir.parent).as_posix()
        resolved = path.resolve()
        wrapper = None
        if resolved == kernel_hpp:
            kernel_hpp_seen = True
            wrapper = (LAUNCH_FN_RE, "hipLaunchKernelGGL", "hmr::launch")
        elif resolved == jit_hip:
            jit_hip_seen = True
            wrapper = (JIT_LAUNCH_FN_RE, "hipModuleLaunchKernel", "hmr_jit_launch")
        violations.extend(scan_text(rel, path.read_text(encoding="utf-8"), wrapper))
    if not kernel_hpp_seen:
        violations.append("csrc/kernel.hpp: not found")
    if not jit_hip_seen:
        violations.append("csrc/jit.hip: not found")
    return violations


def self_test() -> int:
    ggl_wrapper = (LAUNCH_FN_RE, "hipLaunchKernelGGL", "hmr::launch")
    jit_wrapper = (JIT_LAUNCH_FN_RE, "hipModuleLaunchKernel", "hmr_jit_launch")
    cases = [
        (
            "comments and strings ignored",
            '/* k<<<1,1>>>(); hipLaunchKernelGGL(k); hipModuleLaunchKernel(f); */\n// k<<<1,1>>>();\nconst char *s = "<<< hipLaunchKernelGGL hipModuleLaunchKernel";\nconst char *r = R"x(k<<<1,1>>>();)x";\n',
            None,
            0,
        ),
        (
            "chevron launch caught",
            "void f() { my_kernel<<<grid, block, 0, s>>>(a); }\n",
            None,
            1,
        ),
        (
            "hipLaunchKernelGGL caught",
            "void f() { hipLaunchKernelGGL(k, g, b, 0, s, a); }\n",
            None,
            1,
        ),
        (
            "hipModuleLaunchKernel caught outside jit wrapper",
            "void f() { hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, s, args, nullptr); }\n",
            None,
            1,
        ),
        (
            "hipExtModuleLaunchKernel and hipLaunchKernel caught",
            "void f() { hipExtModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, s, args, nullptr, nullptr, nullptr, 0); hipLaunchKernel(fn, g, b, args, 0, s); }\n",
            None,
            2,
        ),
        (
            "valid hmr::launch wrapper accepted",
            "template <class K> inline void launch(K k) {\n    hipLaunchKernelGGL(k, g, b, 0, s);\n}\n",
            ggl_wrapper,
            0,
        ),
        (
            "valid hmr_jit_launch wrapper accepted",
            "hmr_status hmr_jit_launch(hmr_context_t ctx) {\n    hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, s, args, nullptr);\n}\n",
            jit_wrapper,
            0,
        ),
        (
            "extra hipModuleLaunchKernel outside hmr_jit_launch caught",
            "hmr_status hmr_jit_launch(hmr_context_t ctx) {\n    hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, s, args, nullptr);\n}\nvoid bad() { hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, s, args, nullptr); }\n",
            jit_wrapper,
            1,
        ),
        (
            "extra launch outside wrapper in kernel.hpp caught",
            "template <class K> inline void launch(K k) {\n    hipLaunchKernelGGL(k, g, b, 0, s);\n}\nvoid bad() { k<<<1, 1>>>(); }\n",
            ggl_wrapper,
            1,
        ),
        (
            "chevron inside wrapper rejected",
            "template <class K> inline void launch(K k) {\n    k<<<1, 1>>>();\n}\n",
            ggl_wrapper,
            2,  # chevron violation + missing hipLaunchKernelGGL count
        ),
        (
            "non-launch shift operators ignored",
            "int x = a << b; int y = (1 << 16);\n",
            None,
            0,
        ),
    ]
    failed = 0
    for name, src, wrapper, expected in cases:
        got = scan_text("test.hip", src, allowed_wrapper=wrapper)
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
