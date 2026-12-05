"""Summarizes results.jsonl of `run.py` as Markdown.

    python summarize.py [--csv FILE] RESULTS_DIR [...]

Over the rounds, a figure is the median of the rounds' medians; the CSV file also has their
range, the quartiles and extremes of the runs, and the memory figures. Outputs (64 sampled elements)
and the losses of the first three training steps are compared with those of PyTorch eager.
"""

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REFERENCE = ("torch", "eager")
# Relative tolerances: (outputs, losses), F32 and half. Training amplifies rounding.
TOLERANCE = {"f32": (1e-3, 1e-2), "half": (5e-2, 1e-1)}
METRICS = [("first_ms", "First call in the process (caches filled), ms"),
           ("latency_ms", "Latency, ms"), ("pipelined_ms", "Back to back, ms per call"),
           ("cold_ms", "After a 256 MiB eviction, ms")]


def load(directories):
    records = defaultdict(list)
    for directory in directories:
        with open(Path(directory) / "results.jsonl") as file:
            for line in file:
                r = json.loads(line)
                if r["round"] < 0:  # the round that fills the caches
                    continue
                records[(r["suite"], r["case"], r["framework"], r["variant"])].append(r)
    return records


def value(record, metric):
    v = record.get(metric)
    return v["median"] if isinstance(v, dict) else v


def middle(rounds, get):
    values = [v for v in (get(r) for r in rounds if r["status"] == "ok") if v is not None]
    return (statistics.median(values), min(values), max(values)) if values else None


def label(entry):
    framework, variant = entry
    return framework if variant == "default" else f"{framework} {variant}"


def number(v):
    return f"{v:.3f}" if v < 10 else f"{v:.2f}" if v < 100 else f"{v:.0f}"


def table(title, rows, entries, cell):
    lines = [f"### {title}", "", "| case | " + " | ".join(map(label, entries)) + " |",
             "| --- |" + " ---: |" * len(entries)]
    for row in rows:
        cells = [cell(row, e) for e in entries]
        if any(c != "" for c in cells):
            lines.append(f"| {row} | " + " | ".join(cells) + " |")
    return lines + [""] if len(lines) > 4 else []


def finite(v):
    return v is not None and math.isfinite(v)


def deviation(a, b):
    # A non-finite value (serde_json writes it as null) or a length mismatch counts as infinite.
    if len(a) != len(b) or not all(map(finite, [*a, *b])):
        return float("inf")
    scale = max(map(abs, b)) or 1.0
    return max(abs(x - y) / scale for x, y in zip(a, b))


def checks(records):
    lines, problems = [], []
    worst = {}
    for (_, case, framework, variant), rounds in sorted(records.items()):
        if any(not all(map(finite, [*r.get("losses", []), r.get("final_loss", 0.0),
                                    *r.get("check", [])])) for r in rounds):
            lines.append(f"- {case}, {label((framework, variant))}: non-finite values")
    for (suite, case, framework, variant), rounds in sorted(records.items()):
        reference = records.get((suite, case, *REFERENCE))
        for r in rounds:
            if r["status"] != "ok":
                problems.append(f"- {case}, {label((framework, variant))}: "
                                f"{r['error'].splitlines()[0][:200]}")
                break
        ref = next((r for r in reference or [] if r["status"] == "ok"), None)
        if ref is None or (framework, variant) == REFERENCE:
            continue
        precision = "half" if ("_f16" in case or "_bf16" in case) else "f32"
        for r in rounds:
            for key, tolerance in zip(("check", "losses"), TOLERANCE[precision]):
                if r["status"] == "ok" and key in r and key in ref:
                    d = deviation(r[key], ref[key])
                    name = (case, label((framework, variant)), key, tolerance)
                    worst[name] = max(d, worst.get(name, 0.0))
    for (case, entry, key, tolerance), d in worst.items():
        if d > tolerance:
            lines.append(f"- {case}, {entry}: {key} differ by {d:.2e} (tolerance {tolerance})")
    return ["## Disagreements with PyTorch eager", "", *(lines or ["None."]), "",
            f"({len(worst)} comparisons)", "", "## Failures", "", *(problems or ["None."]), ""]


def write_csv(path, records):
    """One row for each case, program and metric (including startup and newshape)."""
    spread = ("p25", "p75", "min", "max")
    memory = ("allocated_peak", "reserved_peak", "allocated_end", "reserved_end")
    proc_cols = ("vram_process_peak", "vram_board_delta_peak", "power_mean_w", "junction_max_c")
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["suite", "case", "framework", "variant", "caches", "metric", "rounds",
                         "median", "round_low", "round_high", *spread, *memory, *proc_cols])

        def emit(suite, case, framework, variant, caches, metric, good, get_val, get_spread=None):
            m = middle(good, get_val)
            if m is None:
                return

            def across(get):
                found = middle(good, get)
                return "" if found is None else found[0]

            spread_vals = [across(lambda r, s=s: get_spread(r, s)) if get_spread else ""
                           for s in spread]
            writer.writerow([
                suite, case, framework, variant, caches, metric, len(good), *m,
                *spread_vals,
                *(across(lambda r, s=s: r.get("memory", {}).get(s)) for s in memory),
                *(across(lambda r, s=s: r["process"].get(s)) for s in proc_cols),
            ])

        for (suite, case, framework, variant), rounds in sorted(records.items()):
            good = [r for r in rounds if r["status"] == "ok"]
            if suite == "startup":
                for caches in ("cold", "warm"):
                    sub = [r for r in good if r.get("caches") == caches]
                    emit(suite, case, framework, variant, caches, "first_result_wall_ms", sub,
                         lambda r: r["process"].get("first_result_wall_ms"))
                    emit(suite, case, framework, variant, caches, "first_ms", sub,
                         lambda r: r.get("first_ms"))
            elif suite == "newshape":
                emit(suite, case, framework, variant, "", "first_ms", good,
                     lambda r: r.get("first_ms"))
                emit(suite, case, framework, variant, "", "new_shape_median_ms", good,
                     lambda r: statistics.median(r["new_shape_ms"])
                     if r.get("new_shape_ms") else None)
                emit(suite, case, framework, variant, "", "new_shape_max_ms", good,
                     lambda r: max(r["new_shape_ms"]) if r.get("new_shape_ms") else None)
            else:
                for metric, _ in METRICS:
                    emit(suite, case, framework, variant, "", metric, good,
                         lambda r, m=metric: value(r, m),
                         lambda r, s, m=metric: r[m][s] if isinstance(r.get(m), dict) else None)


def main():
    arguments = sys.argv[1:]
    target = None
    if arguments[:1] == ["--csv"]:
        target, arguments = arguments[1], arguments[2:]
    records = load(arguments)
    if target:
        write_csv(target, records)
    suites = list(dict.fromkeys(k[0] for k in records))
    out = []
    for suite in suites:
        keys = [k for k in records if k[0] == suite]
        rows = list(dict.fromkeys(k[1] for k in keys))
        entries = sorted({k[2:] for k in keys},
                         key=lambda e: (e[0] != "homura", e[0] != "torch", e[1]))
        out += [f"## {suite}", ""]

        def rounds(case, entry):
            return records.get((suite, case, *entry), [])

        def timing(metric):
            def cell(case, entry):
                m = middle(rounds(case, entry), lambda r: value(r, metric))
                if m is None:
                    return "failed" if rounds(case, entry) and metric == "latency_ms" else ""
                text = number(m[0])
                base = middle(rounds(case, ("homura", "default")), lambda r: value(r, metric))
                if base and base[0] > 0 and entry[0] != "homura":
                    text += f" ({m[0] / base[0]:.2f}×)"
                return text

            return cell

        if suite == "startup":
            for caches in ("cold", "warm"):
                def cell(case, entry, caches=caches):
                    sub = [r for r in rounds(case, entry) if r.get("caches") == caches]
                    m = middle(sub, lambda r: r["process"]["first_result_wall_ms"])
                    if m is None:
                        return "failed" if sub else ""
                    return number(m[0])

                out += table(f"Process start to first result, {caches} caches, ms", rows,
                             entries, cell)
            continue
        if suite == "newshape":
            def cell(case, entry):
                sub = rounds(case, entry)
                m = middle(sub, lambda r: statistics.median(r["new_shape_ms"]))
                high = middle(sub, lambda r: max(r["new_shape_ms"]))
                if m is None:
                    return "failed" if sub else ""
                return f"{number(m[0])} / {number(high[0])}"

            out += table("First call of a new shape, median / max over 7 shapes, ms", rows,
                         entries, cell)
            continue
        for metric, title in METRICS:
            out += table(title, rows, entries, timing(metric))
        if suite in ("inference", "training"):
            def memory(case, entry):
                m = middle(rounds(case, entry), lambda r: r["process"]["vram_process_peak"])
                own = middle(rounds(case, entry), lambda r: r["memory"].get("allocated_peak"))
                if not m:
                    return ""
                return f"{m[0] / 2**20:.0f}" + (f" / {own[0] / 2**20:.0f}" if own else "")

            out += table("Peak VRAM, MiB: the process (driver) / allocated (framework)", rows,
                         entries, memory)
    heat = [r["process"] for rs in records.values() for r in rs]
    temperatures = [p["junction_max_c"] for p in heat if p["junction_max_c"] is not None]
    powers = [p["power_mean_w"] for p in heat if p["power_mean_w"] is not None]
    if temperatures and powers:
        out += [f"Highest junction temperature {max(temperatures):.0f} °C; mean power of a "
                f"process {min(powers):.0f}–{max(powers):.0f} W.", ""]
    print("\n".join(out + checks(records)))


if __name__ == "__main__":
    main()
