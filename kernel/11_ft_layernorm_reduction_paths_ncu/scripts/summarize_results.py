#!/usr/bin/env python3
import csv
import re
import sys
from pathlib import Path


def parse_bench(path: Path):
    sections = []
    current = None
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("config,"):
            current = {"config": line, "rows": "", "cols": "", "rows_cols": ""}
            parts = dict(item.split("=", 1) for item in line.split(",")[1:] if "=" in item)
            current["rows"] = parts.get("rows", "")
            current["cols"] = parts.get("cols", "")
            current["offset"] = parts.get("offset", "")
            current["rows_cols"] = f'{current["rows"]}x{current["cols"]}'
            current["rows_data"] = []
            sections.append(current)
        elif current and re.match(r"^(block2|warp|joint),", line):
            name, ms, gbps, max_abs, rms, nonfinite = line.split(",")
            current["rows_data"].append(
                {
                    "kernel": name,
                    "ms": float(ms),
                    "gbps": float(gbps),
                    "max_abs": float(max_abs),
                    "rms": float(rms),
                    "nonfinite": int(nonfinite),
                }
            )
    return sections


def csv_metric_values(path: Path):
    values = {}
    if not path.exists():
        return values
    try:
        with path.open(newline="", errors="replace") as f:
            rows = list(csv.reader(f))
        if not rows:
            return values
        header = rows[0]
        units = {}
        if "Metric Name" in header:
            name_idx = header.index("Metric Name")
            value_idx = header.index("Metric Value")
            for row in rows[1:]:
                if len(row) > max(name_idx, value_idx):
                    values[row[name_idx]] = row[value_idx]
        else:
            # Newer ncu --page raw --csv exports one wide row: metric names are columns,
            # units are usually row 2, and measured values are the final row.
            data_row = None
            for row in reversed(rows[1:]):
                if row and row[0].strip().isdigit():
                    data_row = row
                    break
            if data_row:
                if len(rows) > 1:
                    units = dict(zip(header, rows[1]))
                for name, value in zip(header, data_row):
                    values[name] = value
                values["_units"] = units
    except Exception as exc:
        values["_error"] = str(exc)
    return values


def find_metric(metrics, candidates):
    for cand in candidates:
        if cand in metrics:
            return metrics[cand]
    for key, value in metrics.items():
        for cand in candidates:
            if cand in key:
                return value
    return ""


def count_sass(path: Path, pattern: str):
    if not path.exists():
        return 0
    regex = re.compile(pattern)
    return sum(1 for line in path.read_text(errors="replace").splitlines() if regex.search(line))


def as_number(value):
    if value is None:
        return None
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None


def metric_number(metrics, name):
    return as_number(metrics.get(name))


def metric_to_mb(metrics, name):
    value = metric_number(metrics, name)
    if value is None:
        return None
    unit = metrics.get("_units", {}).get(name, "")
    if unit == "byte":
        return value / 1.0e6
    if unit == "Kbyte":
        return value / 1.0e3
    if unit == "Mbyte":
        return value
    if unit == "Gbyte":
        return value * 1.0e3
    return value / 1.0e6


def main():
    out_dir = Path(sys.argv[1])
    bench = parse_bench(out_dir / "benchmark_stdout.txt")

    print("# FasterTransformer Normalization NCU Summary")
    print()
    print(f"- Run directory: `{out_dir}`")
    gpu_path = out_dir / "gpu.txt"
    if gpu_path.exists():
        gpu_line = gpu_path.read_text(errors="replace").strip().splitlines()
        if gpu_line:
            print(f"- GPU: `{gpu_line[0]}`")
    print()

    print("## Event Timing")
    print()
    print("| shape | input | kernel | avg_ms | speedup_vs_block2 | nominal_GBps | max_abs | rms | nonfinite |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for section in bench:
        base = next((r for r in section["rows_data"] if r["kernel"] == "block2"), None)
        base_ms = base["ms"] if base else None
        input_desc = "offset=" + section.get("offset", "")
        for row in section["rows_data"]:
            speedup = base_ms / row["ms"] if base_ms else 0.0
            print(
                f"| {section['rows_cols']} | {input_desc} | {row['kernel']} | "
                f"{row['ms']:.6f} | {speedup:.3f}x | {row['gbps']:.1f} | "
                f"{row['max_abs']:.3g} | {row['rms']:.3g} | {row['nonfinite']} |"
            )
    print()

    print("## NCU Raw Snapshot")
    print()
    print("| kernel | ncu_duration_us | DRAM read MB | DRAM write MB | memory throughput % | SM throughput % | BAR.SYNC SASS | SHFL SASS |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for kernel in ["block2", "warp", "joint"]:
        stem = out_dir / "ncu" / f"layernorm_{kernel}_4096x1024"
        metrics = csv_metric_values(Path(str(stem) + ".raw.csv"))
        duration_value = as_number(find_metric(metrics, ["gpu__time_duration.sum", "gpu__time_duration.avg"]))
        duration = f"{duration_value:.3f}" if duration_value is not None else ""
        dram_read = metric_to_mb(metrics, "dram__bytes_read.sum")
        dram_write = metric_to_mb(metrics, "dram__bytes_write.sum")
        read_mb = f"{dram_read:.3f}" if dram_read is not None else ""
        write_mb = f"{dram_write:.3f}" if dram_write is not None else ""
        sm = find_metric(metrics, ["sm__throughput.avg.pct_of_peak_sustained_elapsed"])
        mem = find_metric(metrics, ["gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"])
        sass = Path(str(stem) + ".sass.txt")
        barriers = count_sass(sass, r"\bBAR\.SYNC\b")
        shuffles = count_sass(sass, r"\bSHFL\b")
        print(f"| {kernel} | {duration} | {read_mb} | {write_mb} | {mem} | {sm} | {barriers} | {shuffles} |")
    print()

    print("## Interpretation Checklist")
    print()
    print("- `warp` removes block-wide barriers from the kernel body; NCU/SASS should show fewer barrier instructions than `block2`.")
    print("- `joint` keeps block synchronization but combines x and x^2 reduction, so it should reduce the number of global input passes versus `block2`.")
    print("- The `offset=10000` run is the numerical stress case; larger `joint` error is expected because E[x^2] - E[x]^2 loses significant bits.")


if __name__ == "__main__":
    main()
