
"""
D 部分：实验结果可视化

生成内容：
1. 全部方法 PSNR 对比图
2. 全部方法 SSIM 对比图
3. C 部分 PSNR 消融实验图
4. C 部分 SSIM 消融实验图
5. 典型图像整体效果对比图
6. 典型图像局部放大对比图

运行：
    python code/make_figures.py
"""

from pathlib import Path
import csv
import math

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image


# ==================== 1. 路径与参数 ====================

BASE = Path(__file__).resolve().parents[2]

RESULT_DIR = BASE / "results" / "D_evaluation"
HIGH_DIR = BASE / "data" / "high"
LOW_DIR = BASE / "data" / "low"

SUMMARY_FILE = RESULT_DIR / "metrics" / "summary_metrics.csv"

FIGURE_DIR = RESULT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

METHODS = [
    "Input_Low",
    "A_CoLIE",
    "B_Gamma",
    "B_HE",
    "B_CLAHE",
    "B_MSR_Retinex",
    "C0_passthrough",
    "C1_fixed",
    "C2_brightness",
    "C3_joint_bilateral",
    "C3G_guided_T05",
    "C3GT_guided_T005",
]

C_METHODS = [
    "C0_passthrough",
    "C1_fixed",
    "C2_brightness",
    "C3_joint_bilateral",
    "C3G_guided_T05",
    "C3GT_guided_T005",
]

# 典型图像及局部区域设置
VISUAL_IMAGE = "1.png"
ZOOM_REGION = (0.25, 0.10, 0.32, 0.60)
ZOOM_SCALE = 2
VISUAL_COLUMNS = 4

plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["xtick.direction"] = "out"
plt.rcParams["ytick.direction"] = "out"


# ==================== 2. 读取评价数据 ====================

def load_summary():
    """读取并检查各方法的评价汇总数据。"""

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"未找到评价文件：{SUMMARY_FILE}\n"
            "请先运行 python modules/d_evaluation/evaluate_all.py"
        )

    with open(
        SUMMARY_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("评价汇总文件中没有数据。")

    row_map = {
        row["method"]: row
        for row in rows
    }

    missing = [
        method for method in METHODS
        if method not in row_map
    ]

    if missing:
        raise ValueError(f"评价数据缺少方法：{missing}")

    required_columns = [
        "PSNR_dB_mean",
        "PSNR_dB_std",
        "SSIM_RGB_mean",
        "SSIM_RGB_std"
    ]

    ordered_rows = [
        row_map[method]
        for method in METHODS
    ]

    for row in ordered_rows:
        for column in required_columns:
            try:
                float(row[column])
            except (KeyError, ValueError, TypeError):
                raise ValueError(
                    f"{row['method']} 的 {column} 数据无效。"
                )

    return ordered_rows


# ==================== 3. 定量对比图 ====================

def draw_bar_chart(
    rows,
    metric_prefix,
    y_label,
    title,
    output_name
):
    """绘制带标准差误差线的指标对比柱状图。"""

    names = [row["method"] for row in rows]

    means = np.array([
        float(row[metric_prefix + "_mean"])
        for row in rows
    ])

    stds = np.array([
        float(row[metric_prefix + "_std"])
        for row in rows
    ])

    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(15, 6))

    bars = ax.bar(
        x,
        means,
        yerr=stds,
        capsize=4,
        width=0.68,
        error_kw={
            "elinewidth": 1.1,
            "capthick": 1.1
        }
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        names,
        rotation=35,
        ha="right",
        fontsize=9
    )

    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(title, fontsize=14, pad=14)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35
    )
    ax.set_axisbelow(True)

    # 标注各方法的平均指标值
    for bar, value in zip(bars, means):
        ax.annotate(
            f"{value:.4f}",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height()
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8
        )

    lower = max(0, float(np.min(means - stds)) * 0.95)
    upper = float(np.max(means + stds))

    if upper > lower:
        ax.set_ylim(
            lower,
            upper + (upper - lower) * 0.18
        )

    fig.tight_layout()

    output_path = FIGURE_DIR / output_name

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"[完成] {output_name}")
    print(f"保存位置：{output_path}")

    return output_path


def plot_all_psnr(rows):
    """绘制全部方法的 PSNR 对比图。"""

    return draw_bar_chart(
        rows,
        "PSNR_dB",
        "PSNR (dB)",
        "PSNR Comparison of All Methods",
        "psnr_all.png"
    )


def plot_all_ssim(rows):
    """绘制全部方法的 SSIM 对比图。"""

    return draw_bar_chart(
        rows,
        "SSIM_RGB",
        "SSIM",
        "SSIM Comparison of All Methods",
        "ssim_all.png"
    )


# ==================== 4. C 部分消融实验图 ====================

def get_c_ablation_rows(rows):
    """筛选 C 部分六组配置的评价数据。"""

    row_map = {
        row["method"]: row
        for row in rows
    }

    missing = [
        method for method in C_METHODS
        if method not in row_map
    ]

    if missing:
        raise ValueError(
            f"C 部分评价数据不完整：{missing}"
        )

    return [
        row_map[method]
        for method in C_METHODS
    ]


def plot_c_psnr(rows):
    """绘制 C 部分 PSNR 消融实验图。"""

    return draw_bar_chart(
        rows,
        "PSNR_dB",
        "PSNR (dB)",
        "PSNR Comparison of C-part Configurations",
        "ablation_psnr.png"
    )


def plot_c_ssim(rows):
    """绘制 C 部分 SSIM 消融实验图。"""

    return draw_bar_chart(
        rows,
        "SSIM_RGB",
        "SSIM",
        "SSIM Comparison of C-part Configurations",
        "ablation_ssim.png"
    )


# ==================== 5. 图像读取与显示 ====================

def read_rgb(path):
    """读取 RGB 图像。"""

    if not path.exists():
        raise FileNotFoundError(f"图像不存在：{path}")

    return Image.open(path).convert("RGB")


def get_display_name(method):
    """获取图表中使用的简短方法名称。"""

    display_names = {
        "Input_Low": "Input Low",
        "A_CoLIE": "A CoLIE",
        "B_Gamma": "B Gamma",
        "B_HE": "B HE",
        "B_CLAHE": "B CLAHE",
        "B_MSR_Retinex": "B MSR Retinex",
        "C0_passthrough": "C0 Passthrough",
        "C1_fixed": "C1 Fixed",
        "C2_brightness": "C2 Brightness",
        "C3_joint_bilateral": "C3 Joint Bilateral",
        "C3G_guided_T05": "C3G Guided T05",
        "C3GT_guided_T005": "C3GT Guided T005"
    }

    return display_names.get(method, method)


# ==================== 6. 整体效果对比图 ====================

def make_full_comparison():
    """生成参考图、低照度输入及全部方法的整体对比图。"""

    image_name = VISUAL_IMAGE

    image_items = [
        ("Reference (High)", read_rgb(HIGH_DIR / image_name)),
        ("Input (Low)", read_rgb(LOW_DIR / image_name))
    ]

    for method in METHODS:
        image_path = RESULT_DIR / method / image_name

        image_items.append((
            get_display_name(method),
            read_rgb(image_path)
        ))

    columns = VISUAL_COLUMNS
    rows = math.ceil(len(image_items) / columns)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, rows * 3.5)
    )

    axes = np.array(axes).reshape(-1)

    for index, (title, image) in enumerate(image_items):
        ax = axes[index]
        ax.imshow(np.asarray(image))
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    for index in range(len(image_items), len(axes)):
        axes[index].axis("off")

    fig.suptitle(
        f"Visual Comparison of Image Enhancement Methods ({image_name})",
        fontsize=15,
        y=0.995
    )

    fig.tight_layout(rect=[0, 0, 1, 0.98])

    output_path = FIGURE_DIR / "visual_comparison.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"[完成] {output_path.name}")
    print(f"对比图像数量：{len(image_items)}")

    return output_path


# ==================== 7. 局部区域放大对比图 ====================

def get_zoom_box(image_size):
    """根据比例计算局部截取区域的像素坐标。"""

    width, height = image_size

    x_ratio, y_ratio, w_ratio, h_ratio = ZOOM_REGION

    left = int(width * x_ratio)
    top = int(height * y_ratio)
    right = int(width * (x_ratio + w_ratio))
    bottom = int(height * (y_ratio + h_ratio))

    left = max(0, min(left, width - 1))
    top = max(0, min(top, height - 1))
    right = max(left + 1, min(right, width))
    bottom = max(top + 1, min(bottom, height))

    return left, top, right, bottom


def make_local_zoom_comparison():
    """截取相同区域并生成各方法的局部放大对比图。"""

    image_name = VISUAL_IMAGE

    reference = read_rgb(HIGH_DIR / image_name)
    low_input = read_rgb(LOW_DIR / image_name)

    box = get_zoom_box(reference.size)

    image_items = [
        ("Reference (High)", reference),
        ("Input (Low)", low_input)
    ]

    for method in METHODS:
        image = read_rgb(
            RESULT_DIR / method / image_name
        )

        image_items.append((
            get_display_name(method),
            image
        ))

    zoom_items = []

    for title, image in image_items:

        if image.size != reference.size:
            raise ValueError(
                f"{title} 与参考图像尺寸不一致："
                f"{image.size} != {reference.size}"
            )

        crop = image.crop(box)

        crop = crop.resize(
            (
                crop.width * ZOOM_SCALE,
                crop.height * ZOOM_SCALE
            ),
            Image.Resampling.LANCZOS
        )

        zoom_items.append((title, crop))

    columns = 4
    rows = math.ceil(len(zoom_items) / columns)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, rows * 3.8)
    )

    axes = np.array(axes).reshape(-1)

    for index, (title, image) in enumerate(zoom_items):
        ax = axes[index]
        ax.imshow(np.asarray(image))
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    for index in range(len(zoom_items), len(axes)):
        axes[index].axis("off")

    fig.suptitle(
        f"Local Detail Comparison ({image_name})",
        fontsize=15,
        y=0.995
    )

    fig.tight_layout(rect=[0, 0, 1, 0.98])

    output_path = FIGURE_DIR / "local_zoom_comparison.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"[完成] {output_path.name}")
    print(f"局部截取坐标：{box}")

    return output_path


# ==================== 8. 主程序 ====================

def main():

    print("=" * 65)
    print("D 部分实验结果可视化")
    print("=" * 65)

    rows = load_summary()

    print(f"读取方法数量：{len(rows)}")

    output_paths = []

    output_paths.append(plot_all_psnr(rows))
    output_paths.append(plot_all_ssim(rows))

    c_rows = get_c_ablation_rows(rows)

    output_paths.append(plot_c_psnr(c_rows))
    output_paths.append(plot_c_ssim(c_rows))

    output_paths.append(make_full_comparison())
    output_paths.append(make_local_zoom_comparison())

    print("\n" + "=" * 65)
    print("图表生成完成")
    print("=" * 65)

    for index, path in enumerate(output_paths, start=1):
        print(f"{index}. {path.name}")

    print(f"\n图表保存目录：{FIGURE_DIR}")
    print(f"共生成 {len(output_paths)} 张图表。")


if __name__ == "__main__":
    main()
