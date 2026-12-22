#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge E2 single-method results for C0 vs C1 vs C3GT."""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any
import numpy as np

METHOD_ORDER = ["C0_CoLIE", "C1_Fixed", "C3GT_Proposed"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_record_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"没有数据可写入：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def make_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, float, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["noise_type"], float(row["noise_level"]), row["method"])].append(row)
    output = []
    for (ntype, level, method), items in sorted(groups.items()):
        psnr = np.asarray([float(x["psnr_db"]) for x in items], dtype=np.float64)
        ssim = np.asarray([float(x["ssim"]) for x in items], dtype=np.float64)
        output.append({
            "noise_type": ntype, "noise_level": level, "method": method,
            "image_count": len(items),
            "psnr_mean": float(psnr.mean()), "psnr_std_population": float(psnr.std(ddof=0)),
            "ssim_mean": float(ssim.mean()), "ssim_std_population": float(ssim.std(ddof=0)),
        })
    return output


def plot_curves(summary: list[dict[str, Any]], figures_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures_dir.mkdir(parents=True, exist_ok=True)
    for ntype in ("gaussian", "salt_pepper"):
        group = [r for r in summary if r["noise_type"] == ntype]
        if not group:
            continue
        for metric, err_key, ylabel in (
            ("psnr_mean", "psnr_std_population", "PSNR (dB)"),
            ("ssim_mean", "ssim_std_population", "SSIM"),
        ):
            fig, ax = plt.subplots(figsize=(7.5, 5.0))
            for method in METHOD_ORDER:
                values = sorted([x for x in group if x["method"] == method], key=lambda x: float(x["noise_level"]))
                if not values:
                    continue
                x = [float(v["noise_level"]) for v in values]
                y = [float(v[metric]) for v in values]
                e = [float(v[err_key]) for v in values]
                ax.errorbar(x, y, yerr=e, marker="o", capsize=3, label=method)
            ax.set_xlabel("Gaussian noise standard deviation (0-255)" if ntype == "gaussian" else "Salt-and-pepper noise density")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ntype.replace('_', ' ').title()} robustness: {ylabel}")
            ax.grid(True, alpha=0.25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(figures_dir / f"{ntype}_{metric.replace('_mean', '')}.png", dpi=200)
            plt.close(fig)


def make_contact_sheets(rows: list[dict[str, str]], figures_dir: Path) -> None:
    from PIL import Image, ImageDraw
    grouped: dict[tuple[str, float, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["noise_type"], float(row["noise_level"]), row["sample_id"])].append(row)
    for (ntype, level, sample_id), items in sorted(grouped.items()):
        by_method = {r["method"]: r for r in items}
        if any(m not in by_method for m in METHOD_ORDER):
            continue
        first = by_method["C0_CoLIE"]
        view_paths = [
            ("Noisy input", resolve_record_path(first["input_path"])),
            ("C0 CoLIE", resolve_record_path(by_method["C0_CoLIE"]["result_path"])),
            ("C1 Fixed", resolve_record_path(by_method["C1_Fixed"]["result_path"])),
            ("C3GT Proposed", resolve_record_path(by_method["C3GT_Proposed"]["result_path"])),
            ("Normal reference", resolve_record_path(first["reference_path"])),
        ]
        images = []
        for label, path in view_paths:
            if path.is_file():
                with Image.open(path) as im:
                    images.append((label, im.convert("RGB").copy()))
        if len(images) != len(view_paths):
            continue
        cell_w, cell_h, margin, header = 320, 250, 12, 30
        sheet = Image.new("RGB", (margin + len(images) * (cell_w + margin), cell_h + header + 2 * margin), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (label, im) in enumerate(images):
            im.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
            x0, y0 = margin + i * (cell_w + margin), margin + header
            draw.text((x0, margin), label, fill="black")
            sheet.paste(im, (x0 + (cell_w - im.width) // 2, y0 + (cell_h - im.height) // 2))
        level_tag = f"sigma_{level:g}" if ntype == "gaussian" else f"density_{level:g}"
        sheet.save(figures_dir / f"compare_{ntype}_{level_tag}_{sample_id}.png")


def main() -> int:
    parser = argparse.ArgumentParser(description="合并 C0/C1/C3GT 三组 E2 结果")
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-subset", action="store_true", help="允许各方法条件/样本不完全一致（正式结果不建议）")
    args = parser.parse_args()
    runs = [p.expanduser().resolve() for p in args.run_dirs]
    out = args.output_dir.expanduser().resolve()
    if out.exists():
        raise SystemExit(f"合并输出目录已存在：{out}；请更换目录或先删除旧结果")

    rows_all: list[dict[str, str]] = []
    method_keys: dict[str, set[tuple[str, float, str]]] = {}
    method_paths: dict[str, dict[tuple[str, float, str], tuple[str, str]]] = {}
    for run in runs:
        path = run / "metrics" / "robustness_per_image.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = read_csv(path)
        methods = {r["method"] for r in rows}
        if len(methods) != 1:
            raise ValueError(f"每个 run-dir 必须只有一种方法：{run}，实际={methods}")
        method = next(iter(methods))
        if method in method_keys:
            raise ValueError(f"方法重复：{method}")
        if method not in METHOD_ORDER:
            raise ValueError(f"不支持的方法：{method}")
        method_keys[method] = {(r["noise_type"], float(r["noise_level"]), r["sample_id"]) for r in rows}
        method_paths[method] = {
            (r["noise_type"], float(r["noise_level"]), r["sample_id"]):
            (str(resolve_record_path(r["input_path"]).resolve()), str(resolve_record_path(r["reference_path"]).resolve()))
            for r in rows
        }
        rows_all.extend(rows)

    missing_methods = set(METHOD_ORDER) - set(method_keys)
    if missing_methods:
        raise ValueError(f"缺少方法结果：{sorted(missing_methods)}")
    base = method_keys[METHOD_ORDER[0]]
    if not args.allow_subset:
        for method in METHOD_ORDER[1:]:
            if method_keys[method] != base:
                raise ValueError(f"{method} 的噪声条件/样本与 C0 不一致；请检查三次运行的参数和输入数据")
            for key in base:
                if method_paths[method][key] != method_paths[METHOD_ORDER[0]][key]:
                    raise ValueError(
                        f"{method} 的原始 noisy 输入或 GT 路径与 C0 不一致：{key}\n"
                        f"当前方法：{method_paths[method][key]}\n"
                        f"C0：{method_paths[METHOD_ORDER[0]][key]}"
                    )
    rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    rows_all.sort(key=lambda r: (r["noise_type"], float(r["noise_level"]), r["sample_id"], rank[r["method"]]))
    summary = make_summary(rows_all)
    write_csv(out / "metrics" / "robustness_per_image.csv", rows_all)
    write_csv(out / "metrics" / "robustness_summary.csv", summary)
    plot_curves(summary, out / "figures")
    make_contact_sheets(rows_all, out / "figures")
    (out / "merge_config.json").write_text(json.dumps({
        "methods": METHOD_ORDER,
        "run_dirs": [str(x) for x in runs],
        "matching_keys": ["noise_type", "noise_level", "sample_id"],
        "aggregation": "mean and population standard deviation (ddof=0)",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已合并 {len(rows_all)} 条逐图记录。")
    print(f"汇总表：{out / 'metrics' / 'robustness_summary.csv'}")
    print(f"曲线与对比图：{out / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
