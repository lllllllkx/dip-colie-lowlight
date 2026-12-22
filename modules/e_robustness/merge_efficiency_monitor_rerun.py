#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Combine the old balanced re-check (rep1/rep2) with the new CPU-monitor
re-test (rep3/rep4/rep5) for 600x400 and 1200x800.

Runtime and RSS stats use all five runs. Process-tree CPU stats use only the
new re-test rows because the old monitor implementation returned zero and is
not valid for CPU-use aggregation.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

METHODS = ["C0_CoLIE", "C1_Fixed", "C3GT_Proposed"]
TARGET_RESOLUTIONS = {(600, 400), (1200, 800)}


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"没有可写出的记录：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def numeric(values: list[Any]) -> list[float]:
    out = []
    for value in values:
        try:
            if value is None or value == "":
                continue
            out.append(float(value))
        except (TypeError, ValueError):
            continue
    return out


def stat_pack(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    median = float(np.median(arr))
    return {
        "mean": mean,
        "sd_population": float(arr.std(ddof=0)),
        "median": median,
        "MAD": float(np.median(np.abs(arr - median))),
        "CV_percent": float(arr.std(ddof=0) / mean * 100.0) if mean else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def make_plots(summary: list[dict[str, Any]], figures_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    order = METHODS
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for method in order:
        group = sorted(
            [r for r in summary if r["method"] == method],
            key=lambda r: r["pixel_count"],
        )
        if not group:
            continue
        x = [r["resolution"] for r in group]
        y = [r["end_to_end_mean"] for r in group]
        e = [r["end_to_end_sd_population"] for r in group]
        ax.errorbar(x, y, yerr=e, marker="o", capsize=4, linewidth=2, label=method)
    ax.set_xlabel("Input image resolution")
    ax.set_ylabel("Mean end-to-end processing time per image (s)")
    ax.set_title("CPU Runtime vs. Input Resolution (5-run combined review)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "Fig8_CPU_Runtime_vs_Resolution_5runs.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.8))
    for method in order:
        group = sorted(
            [r for r in summary if r["method"] == method],
            key=lambda r: r["pixel_count"],
        )
        if not group:
            continue
        ax.plot([r["resolution"] for r in group], [r["end_to_end_CV_percent"] for r in group],
                marker="o", linewidth=2, label=method)
    ax.set_xlabel("Input image resolution")
    ax.set_ylabel("Runtime coefficient of variation (%)")
    ax.set_title("Runtime Variability (5-run combined review)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "Fig8b_Runtime_CV_5runs.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="合并旧 rep1/2 与新 rep3/4/5 的效率计时结果")
    parser.add_argument("--previous-csv", type=Path, required=True, help="旧复核 runtime_per_image_review.csv")
    parser.add_argument("--rerun-csv", type=Path, required=True, help="本次修复监控后的 runtime_per_image_review.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    previous_path = args.previous_csv.resolve()
    rerun_path = args.rerun_csv.resolve()
    output_dir = args.output_dir.resolve()
    if not previous_path.is_file() or not rerun_path.is_file():
        raise SystemExit("找不到 previous-csv 或 rerun-csv 文件。")
    if output_dir.exists():
        raise SystemExit(f"输出目录已存在，为保护旧结果请更换目录：{output_dir}")

    old_rows = read_csv(previous_path)
    new_rows = read_csv(rerun_path)

    # Only use the relevant high/medium resolutions and formal runs.
    filtered_old = []
    for row in old_rows:
        width, height = int(row["width"]), int(row["height"])
        if (width, height) not in TARGET_RESOLUTIONS:
            continue
        if str(row.get("is_warmup", "False")).lower() == "true":
            continue
        row = dict(row)
        row["monitor_source"] = "previous_run_monitor_invalid_cpu_percent"
        # Old process-tree CPU values were produced by the buggy sampler; do
        # not treat their zeros as valid measurements.
        row["process_tree_cpu_percent_mean"] = ""
        row["process_tree_cpu_percent_max"] = ""
        row["process_tree_cpu_valid_samples"] = 0
        filtered_old.append(row)

    filtered_new = []
    for row in new_rows:
        width, height = int(row["width"]), int(row["height"])
        if (width, height) not in TARGET_RESOLUTIONS:
            continue
        if str(row.get("is_warmup", "False")).lower() == "true":
            continue
        row = dict(row)
        row["monitor_source"] = "fixed_process_tree_cpu_monitor"
        filtered_new.append(row)

    merged = filtered_old + filtered_new
    if not merged:
        raise SystemExit("筛选后没有任何正式测量记录。")

    # Validate one unique record per method/sample/resolution/repeat.
    seen: set[tuple[str, str, int, int, int]] = set()
    for row in merged:
        key = (row["method"], row["sample_id"], int(row["width"]), int(row["height"]), int(row["repeat"]))
        if key in seen:
            raise SystemExit(f"重复计时记录：{key}")
        seen.add(key)

    # Verify expected 5 repeats for each method/sample/resolution cell.
    for method in METHODS:
        for width, height in TARGET_RESOLUTIONS:
            for sample_id in sorted({r["sample_id"] for r in merged}):
                selected = [r for r in merged if r["method"] == method and r["sample_id"] == sample_id
                            and int(r["width"]) == width and int(r["height"]) == height]
                repeats = sorted(int(r["repeat"]) for r in selected)
                if repeats != [1, 2, 3, 4, 5]:
                    raise SystemExit(
                        f"{method}/{sample_id}/{width}x{height} 应有 repeat 1–5，实际为 {repeats}。"
                    )

    merged.sort(key=lambda r: (int(r["width"]) * int(r["height"]), r["sample_id"], int(r["repeat"]), METHODS.index(r["method"])))

    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in merged:
        groups[(row["method"], int(row["width"]), int(row["height"]))].append(row)

    summary: list[dict[str, Any]] = []
    table3: list[dict[str, Any]] = []
    for (method, width, height), group in sorted(groups.items(), key=lambda x: (x[0][1] * x[0][2], x[0][0])):
        record: dict[str, Any] = {
            "method": method, "width": width, "height": height,
            "resolution": f"{width}x{height}", "pixel_count": width * height,
            "runs": len(group), "image_count": len({r["sample_id"] for r in group}),
            "repeats": len({int(r["repeat"]) for r in group}),
        }
        for key, prefix in (("preprocess_seconds", "preprocess"),
                            ("colie_seconds", "colie"),
                            ("pipeline_seconds", "end_to_end"),
                            ("worker_elapsed_seconds", "worker_elapsed"),
                            ("peak_rss_mb", "peak_rss")):
            pack = stat_pack(numeric([r.get(key) for r in group]))
            for stat, value in pack.items():
                record[f"{prefix}_{stat}"] = value

        # Only the three new runs have valid process-tree CPU samples.
        valid_cpu = [r for r in group if int(float(r.get("process_tree_cpu_valid_samples") or 0)) > 0]
        cpu_means = numeric([r.get("process_tree_cpu_percent_mean") for r in valid_cpu])
        cpu_maxima = numeric([r.get("process_tree_cpu_percent_max") for r in valid_cpu])
        record["process_tree_cpu_valid_runs"] = len(valid_cpu)
        if cpu_means:
            record["process_tree_cpu_percent_mean_of_run_means"] = float(np.mean(cpu_means))
            record["process_tree_cpu_percent_max_observed"] = float(np.max(cpu_maxima))
        else:
            record["process_tree_cpu_percent_mean_of_run_means"] = ""
            record["process_tree_cpu_percent_max_observed"] = ""
        summary.append(record)

        table3.append({
            "method": method, "resolution": record["resolution"], "runs": record["runs"],
            "images": record["image_count"], "repeats": record["repeats"],
            "preprocess_mean_s": record.get("preprocess_mean"),
            "preprocess_sd_s": record.get("preprocess_sd_population"),
            "colie_mean_s": record.get("colie_mean"),
            "colie_sd_s": record.get("colie_sd_population"),
            "end_to_end_mean_s": record.get("end_to_end_mean"),
            "end_to_end_sd_s": record.get("end_to_end_sd_population"),
            "end_to_end_median_s": record.get("end_to_end_median"),
            "end_to_end_MAD_s": record.get("end_to_end_MAD"),
            "end_to_end_CV_percent": record.get("end_to_end_CV_percent"),
            "peak_rss_mean_mb": record.get("peak_rss_mean"),
            "peak_rss_max_mb": record.get("peak_rss_max"),
            "valid_process_cpu_runs": record["process_tree_cpu_valid_runs"],
            "process_tree_cpu_percent_mean_of_run_means": record["process_tree_cpu_percent_mean_of_run_means"],
        })

    # Paired time deltas with same image/resolution/repeat.
    lookup = {(r["sample_id"], int(r["width"]), int(r["height"]), int(r["repeat"]), r["method"]): r for r in merged}
    paired = []
    keys = sorted({(r["sample_id"], int(r["width"]), int(r["height"]), int(r["repeat"])) for r in merged})
    for sample_id, width, height, repeat in keys:
        c0 = lookup.get((sample_id, width, height, repeat, "C0_CoLIE"))
        if not c0:
            continue
        for method in ("C1_Fixed", "C3GT_Proposed"):
            other = lookup.get((sample_id, width, height, repeat, method))
            if other:
                paired.append({
                    "sample_id": sample_id, "width": width, "height": height,
                    "resolution": f"{width}x{height}", "repeat": repeat,
                    "comparison": f"{method} minus C0_CoLIE",
                    "C0_end_to_end_s": c0["pipeline_seconds"],
                    "method_end_to_end_s": other["pipeline_seconds"],
                    "delta_seconds": float(other["pipeline_seconds"]) - float(c0["pipeline_seconds"]),
                })

    out_metrics = output_dir / "metrics"
    out_records = output_dir / "records"
    out_metrics.mkdir(parents=True)
    out_records.mkdir(parents=True)
    write_csv(out_metrics / "runtime_per_image_5runs.csv", merged)
    write_csv(out_metrics / "runtime_summary_5runs.csv", summary)
    write_csv(out_metrics / "Table3_CPU_Efficiency_5runs.csv", table3)
    write_csv(out_metrics / "paired_runtime_deltas_5runs.csv", paired)
    make_plots(summary, output_dir / "figures")

    (out_records / "merge_protocol.json").write_text(json.dumps({
        "previous_csv": str(previous_path), "rerun_csv": str(rerun_path),
        "resolutions": ["600x400", "1200x800"],
        "methods": METHODS, "repeats_per_image_method_resolution": 5,
        "runtime_and_rss": "combined from old rep1/2 and new rep3/4/5",
        "process_tree_cpu": "only new rep3/4/5 included because old CPU monitor values were invalid zeroes",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print("5 次测量合并成功")
    print(f"逐次数据：{out_metrics / 'runtime_per_image_5runs.csv'}")
    print(f"汇总表：{out_metrics / 'runtime_summary_5runs.csv'}")
    print(f"Table 3：{out_metrics / 'Table3_CPU_Efficiency_5runs.csv'}")
    print(f"配对时间差：{out_metrics / 'paired_runtime_deltas_5runs.csv'}")
    print(f"图表：{output_dir / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
