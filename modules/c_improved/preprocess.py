# -*- coding: utf-8 -*-
"""

链路：RGB -> HSV(V) -> 暗部权重 D -> 噪声权重 Q -> W=D*Q
      -> 双边滤波 B(V) -> V'=(1-W)V+W*B(V) -> 写回 RGB -> 原 CoLIE。

内部统一 float32 / [0,1] / RGB；HSV 换算与作者 color.py 一致（V=max(R,G,B)）。
仅放在 colie_cpu/proposed/，不修改 colie_official。
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def rgb2hsv_np(rgb):
    """rgb (H,W,3) float32 [0,1] -> hsv (H,S,V 均在 [0,1])。"""
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    delta = cmax - cmin
    eps = 1e-12

    h = np.zeros_like(cmax)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    idx = delta > eps
    m = (cmax == r) & idx
    h[m] = (((g - b)[m] / (delta[m] + eps)) % 6.0) / 6.0
    m = (cmax == g) & idx
    h[m] = (((b - r)[m] / (delta[m] + eps)) + 2.0) / 6.0
    m = (cmax == b) & idx
    h[m] = (((r - g)[m] / (delta[m] + eps)) + 4.0) / 6.0

    s = np.where(cmax > eps, delta / (cmax + eps), 0.0).astype(np.float32)
    v = cmax.astype(np.float32)
    return np.stack([h, s, v], axis=2)


def hsv2rgb_np(hsv):
    """hsv (H,W,3) H/S/V 在 [0,1] -> rgb (H,W,3) float32 [0,1]。"""
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    c = v * s
    x = c * (1.0 - np.abs((h * 6.0) % 2.0 - 1.0))
    m = v - c
    z = np.zeros_like(c)

    idx = (h * 6.0).astype(np.uint8) % 6
    lut = [
        (c, x, z), (x, c, z), (z, c, x),
        (z, x, c), (x, z, c), (c, z, x),
    ]
    out = np.zeros_like(np.stack([c, c, c], axis=2))
    for k, (a, bb, cc) in enumerate(lut):
        mask = idx == k
        out[:, :, 0][mask] = a[mask]
        out[:, :, 1][mask] = bb[mask]
        out[:, :, 2][mask] = cc[mask]
    out += m[:, :, None]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def estimate_dark_weight(v, T):
    """D(x)=clip((T-V(x))/T, 0, 1)，越暗权重越大。"""
    return np.clip((T - v) / max(T, 1e-6), 0.0, 1.0).astype(np.float32)


def estimate_noise_weight(v, win=15, sigma_g=1.5, eps=1e-6):
    """Q(x)=clip(a/(1.4826*MAD+eps)-1, 0, 1)，a=|V-Gaussian(V)|；返回 (Q, a)。"""
    k = int(win) if int(win) % 2 == 1 else int(win) + 1
    k = max(3, k)
    blur = cv2.GaussianBlur(v, (0, 0), sigmaX=float(sigma_g))
    a = np.abs(v - blur).astype(np.float32)
    try:
        from skimage.filters import median as sk_median
        from skimage.morphology import square
        center = sk_median(a, square=k, mode="reflect").astype(np.float32)
        dev = np.abs(a - center)
        scale = sk_median(dev, square=k, mode="reflect").astype(np.float32)
    except ImportError:
        kernel = np.ones((k, k), dtype=np.float32) / (k * k)
        center = cv2.filter2D(a, ddepth=-1, kernel=kernel)
        dev = np.abs(a - center)
        scale = cv2.filter2D(dev, ddepth=-1, kernel=kernel)
    score = a / (1.4826 * scale + eps)
    q = np.clip(score - 1.0, 0.0, 1.0).astype(np.float32)
    return q, a


def guided_filter(guide, src, radius=5, eps=0.02):
    """引导滤波（He et al. 2013）：guide/src 均 float32 [0,1]，返回平滑后的 src。"""
    I = guide.astype(np.float32)
    p = src.astype(np.float32)
    k = (2 * int(radius) + 1, 2 * int(radius) + 1)
    bf = lambda x: cv2.boxFilter(x, ddepth=-1, ksize=k, normalize=True)
    mean_I, mean_p = bf(I), bf(p)
    var_I = bf(I * I) - mean_I * mean_I
    cov_Ip = bf(I * p) - mean_I * mean_p
    a = cov_Ip / (var_I + float(eps))
    b = mean_p - a * mean_I
    return np.clip(bf(a) * I + bf(b), 0.0, 1.0).astype(np.float32)


def apply_filter(v, filter_type, d_param, sigma_s, sigma_r, radius, eps):
    """按 filter_type 选择双边滤波或自引导滤波（以 V 自身作引导图）。"""
    if filter_type == "guided":
        return guided_filter(v, v, radius=radius, eps=eps)
    return cv2.bilateralFilter(v, d=d_param, sigmaColor=sigma_r, sigmaSpace=sigma_s)


def preprocess_rgb(rgb_u8, mode, T, sigma_s, sigma_r, win, d_param,
                   filter_type="bilateral", radius=5, eps=0.02):
    """rgb_u8 (H,W,3) uint8 -> (out_u8, inter)，inter 为各中间图 float32 [0,1]。"""
    rgb = rgb_u8.astype(np.float32) / 255.0
    hsv = rgb2hsv_np(rgb)
    v = hsv[:, :, 2].copy()

    d = estimate_dark_weight(v, T)
    q, resid = estimate_noise_weight(v, win=win)

    smooth = lambda: apply_filter(v, filter_type, d_param, sigma_s, sigma_r, radius, eps)
    if mode == "passthrough":
        w = np.zeros_like(v)
        b_v = v.copy()
    elif mode == "fixed":
        w = np.ones_like(v)
        b_v = smooth()
    elif mode == "brightness":
        w = d
        b_v = smooth()
    elif mode == "noise":
        w = q
        b_v = smooth()
    elif mode == "joint":
        w = d * q
        b_v = smooth()
    else:
        raise ValueError("unknown mode: %s" % mode)

    v_new = np.clip((1.0 - w) * v + w * b_v, 0.0, 1.0).astype(np.float32)
    hsv_new = hsv.copy()
    hsv_new[:, :, 2] = v_new
    rgb_new = hsv2rgb_np(hsv_new)
    out_u8 = (rgb_new * 255.0).round().astype(np.uint8)

    inter = {
        "V": v, "D": d, "Q": q, "W": w, "R": resid,
        "B_V": b_v, "V_new": v_new, "RGB_pre": rgb_new,
    }
    return out_u8, inter


def save_gray(img_float, path):
    """把 [0,1] float 灰度图存成 uint8 PNG。"""
    Image.fromarray((np.clip(img_float, 0, 1) * 255.0).round().astype(np.uint8)).save(path)


def main():
    project_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Member C: noise-aware brightness-adaptive bilateral filter")
    ap.add_argument("--input_folder", default=str(project_root / "data" / "low"))
    ap.add_argument("--output_folder", default=str(project_root / "results" / "C_improved" / "C_preprocessed"))
    ap.add_argument("--intermediate_folder", default=None,
                    help="若指定，则保存 V/D/Q/W/R/B(V)/V' 中间图")
    ap.add_argument("--mode", default="joint",
                    choices=["passthrough", "fixed", "brightness", "noise", "joint"],
                    help="C0=passthrough, C1=fixed, C2=brightness, C3=joint, noise=A2消融")
    ap.add_argument("--T", type=float, default=0.5)
    ap.add_argument("--sigma_s", type=float, default=10.0, help="双边滤波空间域 sigma（像素）")
    ap.add_argument("--sigma_r", type=float, default=0.10, help="双边滤波值域 sigma（V 在 [0,1]）")
    ap.add_argument("--win", type=int, default=15, help="噪声估计局部窗口（奇数）")
    ap.add_argument("--d", dest="d_param", type=int, default=-1,
                    help="cv2.bilateralFilter 的 d，-1 表示由 sigma_s 自动决定")
    ap.add_argument("--filter", dest="filter_type", choices=["bilateral", "guided"],
                    default="bilateral", help="滤波算子：bilateral(默认) / guided(引导滤波)")
    ap.add_argument("--radius", type=int, default=5, help="引导滤波窗口半径")
    ap.add_argument("--eps", type=float, default=0.02, help="引导滤波正则项 eps（V 在 [0,1]）")
    args = ap.parse_args()

    src = Path(args.input_folder)
    dst = Path(args.output_folder)
    dst.mkdir(parents=True, exist_ok=True)
    inter_root = Path(args.intermediate_folder) if args.intermediate_folder else None
    if inter_root:
        inter_root.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in src.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise SystemExit("no images found in %s" % src)

    for p in files:
        rgb_u8 = np.array(Image.open(p).convert("RGB"))
        out_u8, inter = preprocess_rgb(
            rgb_u8, args.mode, args.T, args.sigma_s, args.sigma_r, args.win, args.d_param,
            args.filter_type, args.radius, args.eps
        )
        Image.fromarray(out_u8).save(dst / p.name)

        if inter_root:
            sub = inter_root / p.stem
            sub.mkdir(parents=True, exist_ok=True)
            for name, arr in inter.items():
                if arr.ndim == 2:
                    save_gray(arr, sub / (name + ".png"))
            Image.fromarray(
                (np.clip(inter["RGB_pre"], 0, 1) * 255.0).round().astype(np.uint8)
            ).save(sub / "RGB_pre.png")

        print("processed:", p.name)

    params = {
        "module": "memberC_preprocess",
        "mode": args.mode,
        "T": args.T,
        "sigma_s": args.sigma_s,
        "sigma_r": args.sigma_r,
        "win": args.win,
        "d": args.d_param,
        "filter": args.filter_type,
        "radius": args.radius,
        "eps": args.eps,
        "input_folder": str(src),
        "output_folder": str(dst),
        "count": len(files),
    }
    params_path = (inter_root or dst) / "params.json"
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)
    print("done. count=%d params=%s" % (len(files), json.dumps(params, ensure_ascii=False)))


if __name__ == "__main__":
    main()
