#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnose black/white salt-and-pepper response of the final C3GT preprocessor.

This is a preprocessing-only experiment. It does NOT run CoLIE.
It reconstructs the exact salt/pepper masks from the E1 manifest's per-image
seeds, verifies that the reconstructed noisy image exactly matches the saved
E1 image, then measures black/white impulse residuals before and after C3GT.

Expected project layout:
  data/high/                         # normal-exposure RGB references
  data/synthetic_noise/
    clean_dark/gamma_2/<id>.png
    salt_pepper/gamma_2/density_0.005/<id>.png
    salt_pepper/gamma_2/density_0.01/<id>.png
    salt_pepper/gamma_2/density_0.02/<id>.png
    noise_manifest.csv
  modules/c_improved/preprocess.py

Run from E/code, e.g.:
  python diagnose_salt_pepper.py --densities 0.01 --max-images 1
  python diagnose_salt_pepper.py

Outputs:
  E/results/E2_diagnostics/salt_pepper/
    diagnostic_per_image.csv
    diagnostic_summary.csv
    figures/*.png
    diagnostic_config.json
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def natural_key(path: Path) -> list[Any]:
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"没有可写入的记录：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"缺少 E1 噪声参数清单：{path}\n"
            "请确认 E/data/synthetic_noise/noise_manifest.csv 存在。"
        )
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"噪声参数清单为空：{path}")
    required = {"noise_type", "noise_level", "source_filename", "output_path", "effective_seed", "gamma"}
    missing = required - set(rows[0].keys())
    if missing:
        raise ValueError(f"noise_manifest.csv 缺少字段：{sorted(missing)}")
    return rows


def resolve_manifest_record(
    manifest: list[dict[str, str]], noise_path: Path, data_root: Path, density: float
) -> dict[str, str]:
    target_rel = noise_path.resolve().relative_to(data_root.resolve()).as_posix().lower()
    target_name = noise_path.name.lower()
    candidates = []
    for row in manifest:
        if row.get("noise_type", "").strip().lower() != "salt_pepper":
            continue
        try:
            level = float(row.get("noise_level", "nan"))
        except ValueError:
            continue
        if abs(level - density) > 1e-12:
            continue
        row_path = row.get("output_path", "").replace("\\", "/").lower()
        if row_path == target_rel or (Path(row_path).name.lower() == target_name and row.get("source_filename", "").lower() == target_name):
            candidates.append(row)
    if len(candidates) != 1:
        # A safe fallback by noise type/level and source filename; still require uniqueness.
        candidates = [
            row for row in manifest
            if row.get("noise_type", "").strip().lower() == "salt_pepper"
            and row.get("source_filename", "").lower() == target_name
            and abs(float(row.get("noise_level", "nan")) - density) <= 1e-12
        ]
    if len(candidates) != 1:
        raise ValueError(
            f"无法在 manifest 中唯一定位 {noise_path.name}, density={density} 的记录；"
            
            f"匹配数={len(candidates)}。请检查 noise_manifest.csv。"
        )
    return candidates[0]


def reconstruct_sp_masks(
    shape: tuple[int, int, int], density: float, effective_seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce E1 generator masks exactly (shared spatial RGB mask)."""
    h, w, _ = shape
    rng = np.random.default_rng(int(effective_seed))
    selected = rng.random((h, w)) < density
    salt = selected & (rng.random((h, w)) < 0.5)
    pepper = selected & ~salt
    return salt, pepper


def apply_masks(clean_dark: np.ndarray, salt: np.ndarray, pepper: np.ndarray) -> np.ndarray:
    reconstructed = clean_dark.copy()
    reconstructed[salt] = 255
    reconstructed[pepper] = 0
    return reconstructed


def load_c3gt_preprocessor(script_path: Path):
    if not script_path.is_file():
        raise FileNotFoundError(
            f"找不到 C3GT 预处理代码：{script_path}\n"
            "请确认共享预处理文件位于 modules/c_improved/preprocess.py。"
        )
    spec = importlib.util.spec_from_file_location("c3gt_preprocess_diagnostic", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 C3GT 代码：{script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "preprocess_rgb"):
        raise AttributeError("C3GT preprocess.py 中未找到 preprocess_rgb()")

    # Match the E2 runner's API-compatibility calculation. The source C module
    # uses skimage median(..., square=k), which is incompatible with current
    # scikit-image; SciPy median_filter provides the same square-window local
    # median/MAD calculation and reflect boundary condition.
    def estimate_noise_weight_compat(v, win=15, sigma_g=1.5, eps=1e-6):
        import cv2
        from scipy.ndimage import median_filter
        k = int(win) if int(win) % 2 == 1 else int(win) + 1
        k = max(3, k)
        blur = cv2.GaussianBlur(v, (0, 0), sigmaX=float(sigma_g))
        residual = np.abs(v - blur).astype(np.float32)
        center = median_filter(residual, size=k, mode="reflect").astype(np.float32)
        deviation = np.abs(residual - center)
        scale = median_filter(deviation, size=k, mode="reflect").astype(np.float32)
        score = residual / (1.4826 * scale + eps)
        q = np.clip(score - 1.0, 0.0, 1.0).astype(np.float32)
        return q, residual

    module.estimate_noise_weight = estimate_noise_weight_compat
    return module


def pixel_mae(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    err = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
    return float(err[mask].mean())


def fraction_better(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    e0 = np.abs(before.astype(np.float32) - after.astype(np.float32)).mean(axis=2)
    # Here `after` is the processed output and `before` the noisy input would
    # not be the GT. This helper is deliberately not used for the final score.
    return float(np.mean(e0[mask]))


def save_diagnostic_figure(
    clean: np.ndarray, noisy: np.ndarray, processed: np.ndarray,
    salt: np.ndarray, pepper: np.ndarray,
    before_err: np.ndarray, after_err: np.ndarray,
    inter: dict[str, np.ndarray], density: float, sample_id: str,
    salt_before: float, salt_after: float, pepper_before: float, pepper_after: float,
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = clean.astype(np.float32) / 255.0
    overlay = base.copy()
    overlay[pepper] = (0.0, 0.35, 1.0)   # pepper: blue
    overlay[salt] = (1.0, 0.12, 0.12)    # salt: red

    # Show residual only at the corresponding impulse class. This avoids a
    # mostly-black full-frame error map hiding the isolated pixels.
    pepper_before_map = np.ma.masked_where(~pepper, before_err)
    pepper_after_map = np.ma.masked_where(~pepper, after_err)
    salt_before_map = np.ma.masked_where(~salt, before_err)
    salt_after_map = np.ma.masked_where(~salt, after_err)

    panels = [
        ("Clean dark reference", clean, None, "rgb"),
        ("Noisy input", noisy, None, "rgb"),
        ("C3GT preprocessed", processed, None, "rgb"),
        ("Impulse masks (pepper=blue, salt=red)", overlay, None, "rgb"),
        ("Pepper error BEFORE", pepper_before_map, "inferno", "error"),
        ("Pepper error AFTER", pepper_after_map, "inferno", "error"),
        ("Salt error BEFORE", salt_before_map, "inferno", "error"),
        ("Salt error AFTER", salt_after_map, "inferno", "error"),
        ("Dark weight D", inter["D"], "viridis", "weight"),
        ("Noise weight Q", inter["Q"], "viridis", "weight"),
        ("Joint weight W=D×Q", inter["W"], "viridis", "weight"),
        ("Absolute preprocessing change", np.abs(processed.astype(np.float32) - noisy.astype(np.float32)).mean(axis=2), "magma", "error"),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(19, 12), constrained_layout=True)
    error_mappables = []
    for ax, (title, image, cmap, kind) in zip(axes.ravel(), panels):
        if kind == "rgb":
            ax.imshow(image, interpolation="nearest")
        elif kind == "weight":
            ax.imshow(image, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        else:
            cm = plt.get_cmap(cmap).copy()
            # Impulse pixels are sparse (0.5%-2% of the image). A white
            # masked background makes the valid error pixels look like an
            # entirely blank panel when the figure is scaled down. Use a
            # dark neutral background and nearest-neighbour rendering so the
            # retained impulse errors remain visible at presentation size.
            cm.set_bad((0.12, 0.12, 0.12, 1.0))
            vmax = 255 if kind == "error" else None
            im = ax.imshow(image, cmap=cm, vmin=0, vmax=vmax, interpolation="nearest")
            if kind == "error":
                error_mappables.append(im)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    # One shared scale makes BEFORE/AFTER and salt/pepper panels comparable.
    if error_mappables:
        fig.colorbar(error_mappables[0], ax=axes[1, :], shrink=0.82,
                     location="bottom", pad=0.02, label="Mean absolute RGB error (0–255)")
    fig.suptitle(
        f"C3GT salt-and-pepper diagnosis | {sample_id} | p={density:g}\n"
        f"Pepper MAE {pepper_before:.2f}→{pepper_after:.2f} | "
        f"Salt MAE {salt_before:.2f}→{salt_after:.2f}", fontsize=13
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    e_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="诊断 C3GT 对黑色/白色椒盐噪声的响应，只运行预处理，不运行 CoLIE。")
    parser.add_argument("--data-dir", type=Path, default=e_root / "data" / "synthetic_noise")
    parser.add_argument("--preprocess-script", type=Path, default=e_root / "modules" / "c_improved" / "preprocess.py")
    parser.add_argument("--output-dir", type=Path, default=e_root / "results" / "E2_diagnostics" / "salt_pepper")
    parser.add_argument("--densities", nargs="+", type=float, default=[0.005, 0.01, 0.02])
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--figure-sample", type=str, default="146", help="每个噪声密度生成哪张图的诊断可视化；默认 146；设为 all 则每张都生成")
    parser.add_argument("--resume", action="store_true", help="从 diagnostic_per_image_partial.csv 继续，跳过已完成的密度/图像组合")
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--T", type=float, default=0.05)
    parser.add_argument("--win", type=int, default=15)
    parser.add_argument("--radius", type=int, default=15)
    parser.add_argument("--eps", type=float, default=0.05)
    parser.add_argument("--verify-noise-reconstruction", action="store_true", default=True)
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    manifest = load_manifest(data_dir / "noise_manifest.csv")
    pre = load_c3gt_preprocessor(args.preprocess_script.resolve())
    clean_dir = data_dir / "clean_dark" / f"gamma_{args.gamma:g}"
    if not clean_dir.is_dir():
        # accept gamma_2.0 naming when gamma is 2
        clean_dir = data_dir / "clean_dark" / f"gamma_{args.gamma:.1f}"
    if not clean_dir.is_dir():
        raise FileNotFoundError(f"找不到 clean_dark 目录：{clean_dir}")

    import cv2  # environment check and diagnostic context
    rows: list[dict[str, Any]] = []
    partial_csv = output_dir / "diagnostic_per_image_partial.csv"
    completed: set[tuple[float, str]] = set()
    if args.resume and partial_csv.is_file():
        with partial_csv.open("r", newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        completed = {(float(r["noise_density"]), str(r["sample_id"])) for r in rows}
        print(f"断点续跑：已载入 {len(rows)} 条完成记录，将跳过这些密度/图像组合。")
    figure_dir = output_dir / "figures"
    print("=" * 72)
    print("C3GT 黑白椒盐噪声响应诊断（仅预处理，不运行 CoLIE）")
    print(f"数据目录：{data_dir}")
    print(f"预处理代码：{args.preprocess_script.resolve()}")
    print(f"噪声密度：{args.densities}")
    print(f"C3GT 参数：mode=joint, filter=guided, T={args.T}, win={args.win}, radius={args.radius}, eps={args.eps}")
    print("=" * 72)

    for density in args.densities:
        input_dir = data_dir / "salt_pepper" / f"gamma_{args.gamma:g}" / f"density_{density:g}"
        if not input_dir.is_dir():
            input_dir = data_dir / "salt_pepper" / f"gamma_{args.gamma:.1f}" / f"density_{density:g}"
        if not input_dir.is_dir():
            raise FileNotFoundError(f"缺少椒盐噪声输入目录：{input_dir}")
        image_paths = sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS], key=natural_key)
        if args.max_images is not None:
            image_paths = image_paths[:args.max_images]
        if not image_paths:
            raise FileNotFoundError(f"目录中没有图像：{input_dir}")

        for index, noisy_path in enumerate(image_paths, start=1):
            if (float(density), noisy_path.stem) in completed:
                print(f"[{density:g} | {index}/{len(image_paths)}] {noisy_path.stem}: 已完成，跳过")
                continue
            record = resolve_manifest_record(manifest, noisy_path, data_dir, density)
            sample_id = noisy_path.stem
            clean_path = clean_dir / noisy_path.name
            if not clean_path.is_file():
                raise FileNotFoundError(f"缺少对应的无噪声暗化参考：{clean_path}")
            clean = load_rgb(clean_path)
            noisy = load_rgb(noisy_path)
            if clean.shape != noisy.shape:
                raise ValueError(f"clean/noisy 尺寸不一致：{clean_path} vs {noisy_path}")

            effective_seed = int(record["effective_seed"])
            salt, pepper = reconstruct_sp_masks(clean.shape, density, effective_seed)
            reconstructed = apply_masks(clean, salt, pepper)
            exact_match = bool(np.array_equal(reconstructed, noisy))
            if args.verify_noise_reconstruction and not exact_match:
                mismatch = np.any(reconstructed != noisy, axis=2)
                raise RuntimeError(
                    f"噪声掩膜重建未通过：{noisy_path.name}, density={density:g}，"
                    f"不一致像素={int(mismatch.sum())}。请检查 E1 生成程序版本、manifest seed 或 clean_dark 是否匹配。"
                )

            processed, inter = pre.preprocess_rgb(
                noisy, mode="joint", T=args.T,
                sigma_s=10.0, sigma_r=0.10, win=args.win, d_param=-1,
                filter_type="guided", radius=args.radius, eps=args.eps,
            )
            if processed.shape != noisy.shape:
                raise ValueError(f"C3GT 输出尺寸变化：{processed.shape} vs {noisy.shape}")

            # Error against the exact pre-noise darkened image, computed per pixel
            # as the mean absolute RGB error (range 0..255).
            err_before = np.abs(noisy.astype(np.float32) - clean.astype(np.float32)).mean(axis=2)
            err_after = np.abs(processed.astype(np.float32) - clean.astype(np.float32)).mean(axis=2)
            before_err_map = err_before
            after_err_map = err_after

            salt_before = pixel_mae(noisy, clean, salt)
            salt_after = pixel_mae(processed, clean, salt)
            pepper_before = pixel_mae(noisy, clean, pepper)
            pepper_after = pixel_mae(processed, clean, pepper)
            salt_reduction = (salt_before - salt_after) / salt_before * 100.0 if salt_before > 0 else float("nan")
            pepper_reduction = (pepper_before - pepper_after) / pepper_before * 100.0 if pepper_before > 0 else float("nan")

            nonnoise = ~(salt | pepper)
            collateral_mae = pixel_mae(processed, clean, nonnoise)
            noisy_nonnoise_mae = pixel_mae(noisy, clean, nonnoise)
            collateral_delta = float(np.abs(processed.astype(np.float32) - noisy.astype(np.float32)).mean(axis=2)[nonnoise].mean())
            unchanged_3 = float((np.abs(processed.astype(np.int16) - noisy.astype(np.int16)).max(axis=2)[nonnoise] <= 3).mean())

            d_map, q_map, w_map = inter["D"], inter["Q"], inter["W"]
            row = {
                "sample_id": sample_id,
                "noise_density": density,
                "width": clean.shape[1],
                "height": clean.shape[0],
                "effective_seed": effective_seed,
                "mask_reconstruction_exact": exact_match,
                "salt_pixels": int(salt.sum()),
                "pepper_pixels": int(pepper.sum()),
                "observed_total_noise_density": float((salt | pepper).mean()),
                "salt_mae_before": salt_before,
                "salt_mae_after": salt_after,
                "salt_error_reduction_percent": salt_reduction,
                "salt_mean_D": float(d_map[salt].mean()) if salt.any() else float("nan"),
                "salt_mean_Q": float(q_map[salt].mean()) if salt.any() else float("nan"),
                "salt_mean_W": float(w_map[salt].mean()) if salt.any() else float("nan"),
                "pepper_mae_before": pepper_before,
                "pepper_mae_after": pepper_after,
                "pepper_error_reduction_percent": pepper_reduction,
                "pepper_mean_D": float(d_map[pepper].mean()) if pepper.any() else float("nan"),
                "pepper_mean_Q": float(q_map[pepper].mean()) if pepper.any() else float("nan"),
                "pepper_mean_W": float(w_map[pepper].mean()) if pepper.any() else float("nan"),
                "salt_residual_gt_20_fraction_before": float((err_before[salt] > 20).mean()) if salt.any() else float("nan"),
                "salt_residual_gt_20_fraction_after": float((err_after[salt] > 20).mean()) if salt.any() else float("nan"),
                "pepper_residual_gt_20_fraction_before": float((err_before[pepper] > 20).mean()) if pepper.any() else float("nan"),
                "pepper_residual_gt_20_fraction_after": float((err_after[pepper] > 20).mean()) if pepper.any() else float("nan"),
                "nonnoise_mae_before": noisy_nonnoise_mae,
                "nonnoise_mae_after": collateral_mae,
                "nonnoise_mean_abs_change_by_preprocess": collateral_delta,
                "nonnoise_pixels_changed_le_3_levels_fraction": unchanged_3,
            }
            rows.append(row)

            # Large maps and a diagnostic figure are saved only for the
            # representative sample (146 by default). Metrics are computed for
            # every image; saving 8 maps per image is unnecessary and slow.
            selected_for_figure = (
                args.figure_sample.lower() == "all"
                or sample_id == args.figure_sample
                or (args.figure_sample.lower() == "first" and index == 1)
            )
            if selected_for_figure:
                sample_out = output_dir / "intermediate" / f"density_{density:g}" / sample_id
                sample_out.mkdir(parents=True, exist_ok=True)
                Image.fromarray(processed, mode="RGB").save(sample_out / "C3GT_preprocessed.png")
                Image.fromarray((salt.astype(np.uint8) * 255)).save(sample_out / "salt_mask.png")
                Image.fromarray((pepper.astype(np.uint8) * 255)).save(sample_out / "pepper_mask.png")
                for name in ("D", "Q", "W", "V", "V_new"):
                    arr = np.asarray(inter[name], dtype=np.float32)
                    Image.fromarray((np.clip(arr, 0, 1) * 255).round().astype(np.uint8)).save(sample_out / f"{name}.png")
                fig_path = figure_dir / f"diagnose_density_{density:g}_{sample_id}.png"
                save_diagnostic_figure(
                    clean, noisy, processed, salt, pepper,
                    before_err_map, after_err_map, inter,
                    density, sample_id, salt_before, salt_after,
                    pepper_before, pepper_after, fig_path,
                )
            # Save a checkpoint after every image, so interruption does not
            # discard already completed diagnostic measurements.
            save_csv(partial_csv, rows)
            completed.add((float(density), sample_id))
            print(
                f"[{density:g} | {index}/{len(image_paths)}] {sample_id}: "
                f"Pepper MAE {pepper_before:.2f}->{pepper_after:.2f} ({pepper_reduction:+.1f}%), "
                f"Salt MAE {salt_before:.2f}->{salt_after:.2f} ({salt_reduction:+.1f}%), "
                f"mean W pepper={row['pepper_mean_W']:.4f}, salt={row['salt_mean_W']:.4f}"
            )

    # Summarize equally across images (not pooling all pixels, so every image has equal weight).
    grouped: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[float(row["noise_density"])].append(row)
    summary: list[dict[str, Any]] = []
    metrics = [
        "salt_mae_before", "salt_mae_after", "salt_error_reduction_percent",
        "salt_mean_D", "salt_mean_Q", "salt_mean_W",
        "pepper_mae_before", "pepper_mae_after", "pepper_error_reduction_percent",
        "pepper_mean_D", "pepper_mean_Q", "pepper_mean_W",
        "salt_residual_gt_20_fraction_before", "salt_residual_gt_20_fraction_after",
        "pepper_residual_gt_20_fraction_before", "pepper_residual_gt_20_fraction_after",
        "nonnoise_mae_before", "nonnoise_mae_after",
        "nonnoise_mean_abs_change_by_preprocess", "nonnoise_pixels_changed_le_3_levels_fraction",
    ]
    for density, items in sorted(grouped.items()):
        item = {"noise_density": density, "image_count": len(items)}
        for metric in metrics:
            values = np.asarray([float(x[metric]) for x in items], dtype=np.float64)
            item[f"{metric}_mean"] = float(np.nanmean(values))
            item[f"{metric}_std"] = float(np.nanstd(values, ddof=0))
        summary.append(item)

    output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(output_dir / "diagnostic_per_image.csv", rows)
    save_csv(output_dir / "diagnostic_summary.csv", summary)
    config = {
        "data_dir": str(data_dir),
        "preprocess_script": str(args.preprocess_script.resolve()),
        "output_dir": str(output_dir),
        "method": "C3GT: mode=joint, filter=guided, W=D*Q",
        "parameters": {"gamma": args.gamma, "T": args.T, "win": args.win, "radius": args.radius, "eps": args.eps},
        "densities": args.densities,
        "image_count": len(rows),
        "mask_reconstruction": "exact E1 RNG sequence replayed from manifest effective_seed",
        "metrics": "per-pixel mean absolute RGB error against clean_dark reference; per-image summary equally weighted",
        "note": "This analysis isolates the C3GT preprocessing module; CoLIE is not run here.",
    }
    (output_dir / "diagnostic_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    # If the requested figure sample was not present, create one representative
    # figure per density by rerunning only the first listed item would be costly;
    # make the fallback explicit in the console and have users set --figure-sample.
    print("\n诊断完成")
    print(f"逐图结果：{output_dir / 'diagnostic_per_image.csv'}")
    print(f"汇总结果：{output_dir / 'diagnostic_summary.csv'}")
    print(f"诊断图：{figure_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n诊断已中断。已完成结果保留。", file=sys.stderr)
        raise SystemExit(130)
