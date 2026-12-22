#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate paired synthetic low-light images for the CoLIE robustness study.

Pipeline (as specified in the course project guide):
    normal-exposure RGB image -> gamma darkening -> add noise -> save PNG

Default experiment:
    gamma = 2.0
    Gaussian sigma (0-255 scale) = [0, 5, 10, 15]
    Salt-and-pepper density       = [0.005, 0.01, 0.02]
    random seed                   = 20261205

The same generated noisy image must be reused by every method being compared.
This script generates the data only; it does not run CoLIE or evaluate metrics.

Python: 3.10+
Dependencies: numpy, Pillow
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_GAMMA = 2.0
DEFAULT_GAUSSIAN_SIGMAS = (0.0, 5.0, 10.0, 15.0)
DEFAULT_SP_DENSITIES = (0.005, 0.01, 0.02)
DEFAULT_SEED = 20261205

MANIFEST_FIELDS = [
    "sample_id",
    "source_filename",
    "source_path",
    "reference_path",
    "output_path",
    "width",
    "height",
    "gamma",
    "noise_type",
    "noise_level",
    "gaussian_sigma_255",
    "salt_pepper_density",
    "salt_observed_ratio",
    "pepper_observed_ratio",
    "base_seed",
    "effective_seed",
    "noise_order",
    "color_space",
    "channel_noise_mode",
    "pixel_range",
    "image_format",
]


def natural_key(path: Path) -> list[object]:
    """Sort filenames naturally, so 2.png appears before 10.png."""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", path.name)]


def is_relative_to(path: Path, parent: Path) -> bool:
    """Python 3.9-compatible path containment check."""
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def discover_default_input_dir(script_dir: Path) -> Optional[Path]:
    """Find the D-part reference-image folder in common project layouts."""
    candidates: list[Path] = []
    for base in (script_dir, *script_dir.parents):
        candidates.extend(
            [
                base / "E" / "E" / "data" / "high",
                base / "data" / "high",
                base / "A-E" / "E" / "E" / "data" / "high",
            ]
        )
    for candidate in candidates:
        if candidate.is_dir() and any(
            p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            for p in candidate.iterdir()
        ):
            return candidate.resolve()
    return None


def load_rgb_image(path: Path) -> np.ndarray:
    """Load an image as 8-bit RGB and honor its EXIF orientation."""
    try:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            rgb = image.convert("RGB")
            array = np.asarray(rgb, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise RuntimeError(f"无法读取图像：{path}\n原因：{exc}") from exc

    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"图像不是有效的 RGB 三通道数据：{path}，shape={array.shape}")
    return array


def gamma_darkening(rgb: np.ndarray, gamma: float) -> np.ndarray:
    """Apply I_dark = I^gamma on normalized RGB values in [0, 1]."""
    if gamma <= 0:
        raise ValueError(f"gamma 必须大于 0，当前值：{gamma}")
    image_float = rgb.astype(np.float32) / 255.0
    dark_float = np.power(image_float, gamma, dtype=np.float32)
    dark_uint8 = np.floor(np.clip(dark_float, 0.0, 1.0) * 255.0 + 0.5)
    return dark_uint8.astype(np.uint8)


def derive_effective_seed(base_seed: int, key: str) -> int:
    """Derive a stable per-image/per-condition seed (independent of Python hash)."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    key_value = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return (key_value ^ (base_seed & ((1 << 64) - 1))) & ((1 << 64) - 1)


def add_gaussian_noise(
    dark_rgb: np.ndarray, sigma_255: float, rng: np.random.Generator
) -> np.ndarray:
    """Add independent Gaussian noise to each RGB channel.

    sigma_255 is specified on the 0-255 pixel scale and converted to [0, 1].
    """
    if sigma_255 < 0:
        raise ValueError(f"Gaussian sigma 不能小于 0：{sigma_255}")
    if sigma_255 == 0:
        return dark_rgb.copy()

    dark_float = dark_rgb.astype(np.float32) / 255.0
    noise_std = sigma_255 / 255.0
    noise = rng.normal(0.0, noise_std, size=dark_float.shape).astype(np.float32)
    noisy = np.clip(dark_float + noise, 0.0, 1.0)
    return np.floor(noisy * 255.0 + 0.5).astype(np.uint8)


def add_salt_pepper_noise(
    dark_rgb: np.ndarray, density: float, rng: np.random.Generator
) -> tuple[np.ndarray, int, int]:
    """Add salt-and-pepper noise using a shared spatial mask for RGB.

    density is the total fraction of pixels replaced (salt + pepper).
    Replaced pixels are set to white (255,255,255) or black (0,0,0),
    with equal probability. The same mask is applied to all three channels.
    """
    if not 0.0 <= density < 1.0:
        raise ValueError(f"椒盐噪声密度必须满足 0 <= p < 1，当前值：{density}")

    height, width, _ = dark_rgb.shape
    total_pixels = height * width
    selection = rng.random((height, width)) < density
    salt_mask = selection & (rng.random((height, width)) < 0.5)
    pepper_mask = selection & ~salt_mask

    noisy = dark_rgb.copy()
    noisy[salt_mask] = 255
    noisy[pepper_mask] = 0
    return noisy, int(salt_mask.sum()), int(pepper_mask.sum())


def save_rgb_png(array: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="RGB").save(output_path, format="PNG", optimize=False)


def format_number(value: float) -> str:
    """Create stable, filesystem-friendly numeric directory names."""
    return f"{value:g}"


def iter_source_images(input_dir: Path, output_dir: Path) -> list[Path]:
    """Collect supported images, excluding files inside the output directory."""
    files = [
        path for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and not is_relative_to(path, output_dir)
    ]
    return sorted(files, key=natural_key)


def make_manifest_row(
    *,
    source_path: Path,
    input_dir: Path,
    output_path: Path,
    output_dir: Path,
    image_shape: tuple[int, ...],
    gamma: float,
    noise_type: str,
    noise_level: float,
    base_seed: int,
    effective_seed: int,
    sigma_255: Optional[float] = None,
    density: Optional[float] = None,
    salt_count: Optional[int] = None,
    pepper_count: Optional[int] = None,
) -> dict[str, object]:
    height, width = image_shape[:2]
    try:
        source_relative = source_path.resolve().relative_to(input_dir.resolve()).as_posix()
    except ValueError:
        source_relative = source_path.name

    return {
        "sample_id": source_path.stem,
        "source_filename": source_path.name,
        "source_path": source_relative,
        "reference_path": source_relative,
        "output_path": output_path.resolve().relative_to(output_dir.resolve()).as_posix(),
        "width": width,
        "height": height,
        "gamma": gamma,
        "noise_type": noise_type,
        "noise_level": noise_level,
        "gaussian_sigma_255": "" if sigma_255 is None else sigma_255,
        "salt_pepper_density": "" if density is None else density,
        "salt_observed_ratio": "" if salt_count is None else salt_count / (height * width),
        "pepper_observed_ratio": "" if pepper_count is None else pepper_count / (height * width),
        "base_seed": base_seed,
        "effective_seed": effective_seed,
        "noise_order": "gamma_darkening_then_noise",
        "color_space": "RGB",
        "channel_noise_mode": (
            "independent_per_channel" if noise_type == "gaussian"
            else "shared_pixel_mask_across_RGB" if noise_type == "salt_pepper"
            else "none"
        ),
        "pixel_range": "uint8_[0,255]",
        "image_format": "PNG",
    }


def generate_dataset(
    input_dir: Path,
    output_dir: Path,
    gammas: Sequence[float],
    gaussian_sigmas: Sequence[float],
    sp_densities: Sequence[float],
    base_seed: int,
    max_images: Optional[int],
    overwrite: bool,
) -> None:
    input_dir = input_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(f"输入目录不存在：{input_dir}")
    if is_relative_to(output_dir, input_dir):
        raise ValueError(
            "输出目录不能放在输入图像目录内部，以免再次扫描生成的数据。\n"
            f"输入目录：{input_dir}\n输出目录：{output_dir}"
        )
    if not gammas or not gaussian_sigmas or not sp_densities:
        raise ValueError("Gamma、高斯噪声强度和椒盐噪声密度列表均不能为空。")
    if any(g <= 0 for g in gammas):
        raise ValueError("所有 gamma 必须大于 0。")
    if any(s < 0 for s in gaussian_sigmas):
        raise ValueError("所有 Gaussian sigma 必须大于或等于 0。")
    if any(not (0.0 <= p < 1.0) for p in sp_densities):
        raise ValueError("椒盐噪声密度必须满足 0 <= p < 1。")
    if base_seed < 0:
        raise ValueError("随机种子必须为非负整数。")

    source_images = iter_source_images(input_dir, output_dir)
    if max_images is not None:
        if max_images <= 0:
            raise ValueError("--max-images 必须是正整数。")
        source_images = source_images[:max_images]
    if not source_images:
        raise FileNotFoundError(
            f"输入目录中没有找到支持的图像文件：{input_dir}\n"
            f"支持格式：{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    # Duplicate basenames would overwrite outputs and break GT pairing.
    names = [p.name.lower() for p in source_images]
    if len(names) != len(set(names)):
        raise ValueError("输入目录中存在重名图像文件；请先整理文件名，避免输出覆盖。")

    manifest_path = output_dir / "noise_manifest.csv"
    config_path = output_dir / "generation_config.json"
    generated_dirs = [
        output_dir / "clean_dark",
        output_dir / "gaussian",
        output_dir / "salt_pepper",
    ]
    if not overwrite:
        existing = [p for p in [manifest_path, config_path, *generated_dirs] if p.exists()]
        if existing:
            raise FileExistsError(
                "输出目录中已经存在本程序生成的文件/目录。为避免混合不同实验版本，"
                "请更换 --output-dir，或明确添加 --overwrite。\n"
                + "\n".join(str(p) for p in existing)
            )
    else:
        # Remove only this script's known output locations, preserving unrelated files.
        for path in generated_dirs:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
        for path in (manifest_path, config_path):
            if path.exists():
                path.unlink()

    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    total_expected = len(source_images) * len(gammas) * (
        1 + len(gaussian_sigmas) + len(sp_densities)
    )
    generated = 0

    print("=" * 72)
    print("CoLIE 噪声鲁棒性实验：合成低照度数据生成")
    print(f"输入目录：{input_dir}")
    print(f"输出目录：{output_dir}")
    print(f"图像数量：{len(source_images)}")
    print(f"Gamma：{list(gammas)}")
    print(f"Gaussian sigma（0-255）：{list(gaussian_sigmas)}")
    print(f"Salt-and-pepper density：{list(sp_densities)}")
    print(f"基础随机种子：{base_seed}")
    print(f"预计输出图像数：{total_expected}")
    print("=" * 72)

    for image_index, source_path in enumerate(source_images, start=1):
        rgb = load_rgb_image(source_path)
        height, width = rgb.shape[:2]
        print(f"[{image_index}/{len(source_images)}] {source_path.name} ({width}x{height})")

        for gamma in gammas:
            gamma_dir = f"gamma_{format_number(gamma)}"
            dark = gamma_darkening(rgb, gamma)

            # Save the no-noise dark image once; it can serve as the zero-noise reference.
            clean_key = f"{source_path.name}|gamma={gamma:.8g}|noise=none"
            clean_seed = derive_effective_seed(base_seed, clean_key)
            clean_rel = Path("clean_dark") / gamma_dir / f"{source_path.stem}.png"
            clean_path = output_dir / clean_rel
            if clean_path.exists() and not overwrite:
                raise FileExistsError(f"目标文件已存在：{clean_path}；请更换输出目录或使用 --overwrite。")
            save_rgb_png(dark, clean_path)
            rows.append(make_manifest_row(
                source_path=source_path, input_dir=input_dir,
                output_path=clean_path, output_dir=output_dir,
                image_shape=dark.shape, gamma=gamma,
                noise_type="none", noise_level=0.0,
                base_seed=base_seed, effective_seed=clean_seed,
            ))
            generated += 1

            # Gaussian noise: sigma is expressed in 8-bit pixel units.
            for sigma in gaussian_sigmas:
                gaussian_key = f"{source_path.name}|gamma={gamma:.8g}|gaussian|sigma={sigma:.8g}"
                effective_seed = derive_effective_seed(base_seed, gaussian_key)
                rng = np.random.default_rng(effective_seed)
                noisy = add_gaussian_noise(dark, sigma, rng)
                rel_path = (
                    Path("gaussian") / gamma_dir / f"sigma_{format_number(sigma)}"
                    / f"{source_path.stem}.png"
                )
                save_path = output_dir / rel_path
                if save_path.exists() and not overwrite:
                    raise FileExistsError(f"目标文件已存在：{save_path}；请更换输出目录或使用 --overwrite。")
                save_rgb_png(noisy, save_path)
                rows.append(make_manifest_row(
                    source_path=source_path, input_dir=input_dir,
                    output_path=save_path, output_dir=output_dir,
                    image_shape=noisy.shape, gamma=gamma,
                    noise_type="gaussian", noise_level=sigma,
                    sigma_255=sigma, base_seed=base_seed,
                    effective_seed=effective_seed,
                ))
                generated += 1

            # Salt-and-pepper density is the total replaced-pixel ratio.
            for density in sp_densities:
                sp_key = f"{source_path.name}|gamma={gamma:.8g}|salt_pepper|p={density:.8g}"
                effective_seed = derive_effective_seed(base_seed, sp_key)
                rng = np.random.default_rng(effective_seed)
                noisy, salt_count, pepper_count = add_salt_pepper_noise(dark, density, rng)
                rel_path = (
                    Path("salt_pepper") / gamma_dir / f"density_{format_number(density)}"
                    / f"{source_path.stem}.png"
                )
                save_path = output_dir / rel_path
                if save_path.exists() and not overwrite:
                    raise FileExistsError(f"目标文件已存在：{save_path}；请更换输出目录或使用 --overwrite。")
                save_rgb_png(noisy, save_path)
                rows.append(make_manifest_row(
                    source_path=source_path, input_dir=input_dir,
                    output_path=save_path, output_dir=output_dir,
                    image_shape=noisy.shape, gamma=gamma,
                    noise_type="salt_pepper", noise_level=density,
                    density=density, salt_count=salt_count,
                    pepper_count=pepper_count, base_seed=base_seed,
                    effective_seed=effective_seed,
                ))
                generated += 1

    # Write manifest only after all images have been generated successfully.
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    config = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "image_count": len(source_images),
        "source_images": [p.name for p in source_images],
        "gammas": list(gammas),
        "gaussian_sigma_255": list(gaussian_sigmas),
        "salt_pepper_densities": list(sp_densities),
        "base_seed": base_seed,
        "darkening_formula": "I_dark = (I / 255) ** gamma",
        "noise_order": "gamma_darkening_then_noise",
        "gaussian_noise": "independent zero-mean Gaussian noise per RGB channel; sigma converted from 0-255 scale",
        "salt_pepper_noise": "total pixel density p; equal salt/pepper probability; shared spatial mask across RGB; salt=255, pepper=0",
        "output_format": "8-bit RGB PNG",
        "expected_outputs_per_image_per_gamma": 1 + len(gaussian_sigmas) + len(sp_densities),
        "generated_image_count": generated,
        "manifest": manifest_path.name,
        "note": "Use each generated output_path unchanged for every compared enhancement method. reference_path points to the original normal-exposure image under input_dir.",
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n数据生成完成。")
    print(f"实际生成图像：{generated}")
    print(f"参数清单：{manifest_path}")
    print(f"配置记录：{config_path}")
    print("\n目录说明：")
    print("  clean_dark/   Gamma 暗化、未添加噪声的参考输入")
    print("  gaussian/     高斯噪声输入，按 sigma 分目录")
    print("  salt_pepper/  椒盐噪声输入，按 density 分目录")
    print("\n注意：本程序只生成数据，不运行 CoLIE、不计算 PSNR/SSIM。")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    project_root = Path(__file__).resolve().parents[2]
    default_input = discover_default_input_dir(script_dir)
    default_output = project_root / "data" / "synthetic_noise"

    parser = argparse.ArgumentParser(
        description="从正常曝光 RGB 图像生成 CoLIE 噪声鲁棒性实验数据。"
    )
    parser.add_argument(
        "--input-dir", type=Path, default=default_input,
        help="正常曝光参考图像目录；默认自动查找工程中的 data/high，也可手动指定。"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=default_output,
        help=f"输出目录（默认：{default_output}）"
    )
    parser.add_argument(
        "--gammas", type=float, nargs="+", default=[DEFAULT_GAMMA],
        help="Gamma 暗化参数，默认只使用 2.0；可传入多个值，如 --gammas 1.6 2.0 2.4。"
    )
    parser.add_argument(
        "--gaussian-sigmas", type=float, nargs="+", default=list(DEFAULT_GAUSSIAN_SIGMAS),
        help="高斯噪声标准差，按 0-255 像素标度指定。"
    )
    parser.add_argument(
        "--sp-densities", type=float, nargs="+", default=list(DEFAULT_SP_DENSITIES),
        help="椒盐噪声总密度，例如 0.005 0.01 0.02。"
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help=f"基础随机种子（默认：{DEFAULT_SEED}）。"
    )
    parser.add_argument(
        "--max-images", type=int, default=None,
        help="仅处理排序后的前 N 张图像，用于快速烟雾测试。"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="允许覆盖同名输出文件和生成记录。"
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.input_dir is None:
        print(
            "错误：无法自动定位 D 部分的正常曝光图像目录。\n"
            "请使用 --input-dir 指定 D/D/data/high 目录。",
            file=sys.stderr,
        )
        return 2

    try:
        generate_dataset(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            gammas=args.gammas,
            gaussian_sigmas=args.gaussian_sigmas,
            sp_densities=args.sp_densities,
            base_seed=args.seed,
            max_images=args.max_images,
            overwrite=args.overwrite,
        )
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"\n错误：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
