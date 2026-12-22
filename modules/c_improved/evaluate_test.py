# -*- coding: utf-8 -*-
"""成员 C 自查：测试集上计算六组输出的 PSNR/SSIM。

纯 NumPy + OpenCV 实现，不依赖 skimage。与 evaluate.py 同一套算法，
仅把参考图/输出目录换成测试集版本。
"""
import csv
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "data" / "high"
D_RESULT_DIR = ROOT / "results" / "D_evaluation"
C_RESULT_DIR = ROOT / "results" / "C_improved"
GROUPS = ["C0", "C1", "C2", "C3", "C3G", "C3GT"]
RESULT_GROUPS = {
    "C0": "C0_passthrough",
    "C1": "C1_fixed",
    "C2": "C2_brightness",
    "C3": "C3_joint_bilateral",
    "C3G": "C3G_guided_T05",
    "C3GT": "C3GT_guided_T005",
}

C1 = (0.01 * 255.0) ** 2
C2 = (0.03 * 255.0) ** 2


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10(255.0 ** 2 / mse)


def _local_ssim(x, y):
    mu_x = cv2.GaussianBlur(x, (0, 0), 1.5)
    mu_y = cv2.GaussianBlur(y, (0, 0), 1.5)
    mu_xx, mu_yy, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sx2 = cv2.GaussianBlur(x * x, (0, 0), 1.5) - mu_xx
    sy2 = cv2.GaussianBlur(y * y, (0, 0), 1.5) - mu_yy
    sxy = cv2.GaussianBlur(x * y, (0, 0), 1.5) - mu_xy
    ssim_map = ((2 * mu_xy + C1) * (2 * sxy + C2)) / \
               ((mu_xx + mu_yy + C1) * (sx2 + sy2 + C2))
    cutoff = int(math.ceil(3.0 * 1.5))
    return float(np.mean(ssim_map[cutoff:-cutoff, cutoff:-cutoff]))


def ssim(a, b):
    return float(np.mean([
        _local_ssim(a[:, :, c].astype(np.float64), b[:, :, c].astype(np.float64))
        for c in range(a.shape[2])
    ]))


def main():
    ref_files = sorted(REF.glob("*.png"))
    if not ref_files:
        raise SystemExit("no reference images in %s" % REF)

    rows = []
    print("=== 测试集 PSNR/SSIM（自查近似实现）===")
    for g in GROUPS:
        out_dir = D_RESULT_DIR / RESULT_GROUPS[g]
        ps, ss = [], []
        for p in ref_files:
            q = out_dir / p.name
            if not q.exists():
                print("MISSING:", g, p.name); continue
            a = np.array(Image.open(p).convert("RGB"))
            b = np.array(Image.open(q).convert("RGB"))
            if a.shape != b.shape:
                print("SHAPE MISMATCH:", g, p.name); continue
            pv, sv = psnr(a, b), ssim(a, b)
            ps.append(pv); ss.append(sv)
            rows.append((g, p.name, round(pv, 4), round(sv, 6)))
        print("%s | PSNR %.3f +/- %.3f | SSIM %.4f +/- %.4f | n=%d"
              % (g, np.mean(ps), np.std(ps), np.mean(ss), np.std(ss), len(ps)))

    csv_path = C_RESULT_DIR / "C_selfcheck" / "eval_results_test.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group", "image", "psnr", "ssim"])
        w.writerows(rows)
    print("saved:", csv_path)


if __name__ == "__main__":
    main()
