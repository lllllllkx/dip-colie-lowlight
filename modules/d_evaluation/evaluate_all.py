
"""
数字图像处理课程设计——D 部分：图像增强算法统一评价

主要功能：
1. 读取 data/high 中的正常曝光参考图像。
2. 读取 results 中各个方法对应的增强结果。
3. 计算 MSE、PSNR、RGB SSIM 和信息熵。
4. 统计每种方法在全部测试图像上的平均值和标准差。
5. 将逐图像评价结果和汇总结果保存为 CSV 文件。
6. 在控制台输出具体评价数据，便于检查和整理实验报告。

运行方式：
    在项目根目录执行：
    python code/evaluate_all.py

评价数据：
    测试图像：data/high/
    各方法结果：results/D_evaluation/
    输出目录：results/D_evaluation/metrics/
"""

# ============================================================
# 1. 导入所需库
# ============================================================

from pathlib import Path
import csv
import sys

import cv2
import numpy as np
import skimage
from PIL import Image
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)


# ============================================================
# 2. 设置项目路径和实验参数
# ============================================================

# 获取当前脚本所在位置的上一级目录，即项目根目录。
# 这样无论从哪个工作目录执行脚本，都可以正确定位数据文件。
BASE = Path(__file__).resolve().parents[2]

# 正常曝光参考图像所在目录。
REFERENCE_DIR = BASE / "data" / "high"

# 各种图像增强方法的实验结果所在目录。
RESULT_DIR = BASE / "results" / "D_evaluation"

# 评价指标保存目录。
METRICS_DIR = RESULT_DIR / "metrics"

# 如果评价结果目录不存在，则自动创建。
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# 测试图像编号。
# 以参考图像文件名为准，确保所有方法评价相同的图像。
IMAGE_IDS = sorted(
    path.name
    for path in REFERENCE_DIR.glob("*.png")
)

# 本实验实际使用的 12 种方法。
# 文件夹名称必须与 results 目录中的真实名称完全一致。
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

# 本次实验使用 RGB 三通道图像，像素取值范围为 0～255。
DATA_RANGE = 255


# ============================================================
# 3. 图像读取函数
# ============================================================

def read_image(image_path):
    """
    读取图像并统一转换为 RGB 格式。

    参数：
        image_path：图像文件路径。

    返回：
        uint8 类型的 RGB 图像数组。
    """

    image = Image.open(image_path).convert("RGB")

    return np.asarray(image, dtype=np.uint8)


# ============================================================
# 4. 信息熵计算函数
# ============================================================

def calculate_entropy(image):
    """
    计算图像的信息熵。

    计算步骤：
    1. 将 RGB 图像转换为灰度图像。
    2. 统计 0～255 灰度级的像素频数。
    3. 计算各灰度级出现的概率。
    4. 根据信息熵公式计算结果。

    信息熵公式：

        H = -Σ p(i) * log2(p(i))

    其中：
        p(i) 表示灰度级 i 出现的概率。

    返回：
        图像信息熵，单位为 bit。
    """

    # RGB 转灰度。
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # 统计每个灰度级的像素数量。
    histogram = np.bincount(
        gray.ravel(),
        minlength=256
    ).astype(np.float64)

    # 计算非零灰度级对应的概率。
    probabilities = histogram[histogram > 0] / gray.size

    # 根据香农信息熵公式计算信息熵。
    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return float(entropy)


# ============================================================
# 5. 检查实验数据完整性
# ============================================================

def check_data():
    """
    检查参考图像和各方法结果是否完整。

    检查内容：
    1. 是否存在参考图像。
    2. 是否存在所有方法的结果文件夹。
    3. 每个方法是否包含与参考图像完全对应的文件。
    4. 是否存在可用于评价的测试图像。

    如果发现文件缺失或名称不一致，则停止程序，
    避免使用不完整的数据生成错误的评价结果。
    """

    if not IMAGE_IDS:
        raise FileNotFoundError(
            f"未在参考图像目录中找到 PNG 文件：{REFERENCE_DIR}"
        )

    print("=" * 75)
    print("数字图像处理实验——数据完整性检查")
    print("=" * 75)

    print(f"项目目录：{BASE}")
    print(f"参考图像目录：{REFERENCE_DIR}")
    print(f"测试图像数量：{len(IMAGE_IDS)}")
    print(f"评价方法数量：{len(METHODS)}")

    print("\n测试图像列表：")
    print(", ".join(IMAGE_IDS))

    for method in METHODS:

        method_dir = RESULT_DIR / method

        if not method_dir.exists():
            raise FileNotFoundError(
                f"缺少方法结果文件夹：{method_dir}"
            )

        # 获取当前方法目录中所有 PNG 文件名。
        result_files = {
            path.name
            for path in method_dir.glob("*.png")
        }

        # 比较参考图像和当前方法结果的文件名。
        expected_files = set(IMAGE_IDS)

        if result_files != expected_files:

            missing = sorted(expected_files - result_files)
            extra = sorted(result_files - expected_files)

            raise ValueError(
                f"\n方法 {method} 的图像文件不匹配！\n"
                f"缺少文件：{missing}\n"
                f"多余文件：{extra}"
            )

        print(f"[检查通过] {method}：{len(result_files)} 张图像")

    print("\n所有方法的数据完整性检查通过。")


# ============================================================
# 6. 计算单张图像的评价指标
# ============================================================

def evaluate_one_image(reference, result):
    """
    计算单张增强结果图像的评价指标。

    参数：
        reference：正常曝光参考图像。
        result：待评价的增强结果图像。

    评价指标：

    MSE：
        均方误差，反映增强图像与参考图像之间的像素误差。
        数值越小，表示像素差异越小。

    PSNR：
        峰值信噪比，单位为 dB。
        数值越大，通常表示图像与参考图像越接近。

    SSIM：
        结构相似性指数。
        取值通常在 0～1 之间，越接近 1 表示结构相似性越高。

    Entropy：
        信息熵，用于描述图像灰度信息的丰富程度。
        信息熵较大不一定代表图像质量更好，需要结合视觉效果分析。
    """

    # 确保参考图像和结果图像尺寸一致。
    if reference.shape != result.shape:
        raise ValueError(
            f"图像尺寸不一致：参考图像 {reference.shape}，"
            f"结果图像 {result.shape}"
        )

    # 转换为浮点数，避免整数运算导致计算问题。
    reference_float = reference.astype(np.float64)
    result_float = result.astype(np.float64)

    # --------------------------------------------------------
    # 计算 MSE：均方误差
    # --------------------------------------------------------

    mse = np.mean(
        (reference_float - result_float) ** 2
    )

    # --------------------------------------------------------
    # 计算 PSNR：峰值信噪比
    # --------------------------------------------------------

    psnr = peak_signal_noise_ratio(
        reference,
        result,
        data_range=DATA_RANGE
    )

    # --------------------------------------------------------
    # 计算 RGB SSIM：结构相似性
    # --------------------------------------------------------

    ssim = structural_similarity(
        reference,
        result,
        channel_axis=-1,
        data_range=DATA_RANGE
    )

    # --------------------------------------------------------
    # 计算信息熵
    # --------------------------------------------------------

    entropy = calculate_entropy(result)

    return {
        "MSE": float(mse),
        "PSNR_dB": float(psnr),
        "SSIM_RGB": float(ssim),
        "Entropy_bits": float(entropy)
    }


# ============================================================
# 7. 执行所有方法的统一评价
# ============================================================

def evaluate_all_methods():
    """
    对全部增强方法和全部测试图像进行统一评价。

    评价方式：
        对每种方法，依次读取全部参考图像及对应结果，
        计算四项评价指标，并保存每张图像的具体评价数据。

    同时计算每种方法的：
        平均值 mean
        总体标准差 std（ddof=0）
    """

    # 保存逐图像评价数据。
    per_image_results = []

    # 保存各方法的统计汇总数据。
    summary_results = []

    # 需要统计的评价指标。
    metric_names = [
        "MSE",
        "PSNR_dB",
        "SSIM_RGB",
        "Entropy_bits"
    ]

    print("\n" + "=" * 75)
    print("开始进行图像增强算法统一评价")
    print("=" * 75)

    # 逐个评价方法进行计算。
    for method_index, method in enumerate(METHODS, start=1):

        print(
            f"\n[{method_index}/{len(METHODS)}] "
            f"正在评价方法：{method}"
        )

        # 保存当前方法所有图像的指标。
        method_values = {
            name: []
            for name in metric_names
        }

        # 获取当前方法的结果目录。
        method_dir = RESULT_DIR / method

        # 逐张读取参考图像和增强结果。
        for image_name in IMAGE_IDS:

            reference_path = REFERENCE_DIR / image_name
            result_path = method_dir / image_name

            reference = read_image(reference_path)
            result = read_image(result_path)

            # 计算当前图像的四项指标。
            metrics = evaluate_one_image(
                reference,
                result
            )

            # 保存逐图像评价结果。
            row = {
                "image": image_name,
                "method": method,
                **metrics
            }

            per_image_results.append(row)

            # 将当前图像的指标加入统计列表。
            for metric_name in metric_names:
                method_values[metric_name].append(
                    metrics[metric_name]
                )

            print(
                f"  {image_name:<12}"
                f"MSE={metrics['MSE']:>10.4f}  "
                f"PSNR={metrics['PSNR_dB']:>9.4f} dB  "
                f"SSIM={metrics['SSIM_RGB']:.6f}  "
                f"Entropy={metrics['Entropy_bits']:.4f}"
            )

        # ----------------------------------------------------
        # 计算当前方法的平均值和标准差
        # ----------------------------------------------------

        summary_row = {
            "method": method,
            "n": len(IMAGE_IDS)
        }

        for metric_name in metric_names:

            values = np.asarray(
                method_values[metric_name],
                dtype=np.float64
            )

            # 计算平均值。
            mean_value = np.mean(values)

            # 计算总体标准差，ddof=0。
            std_value = np.std(values, ddof=0)

            summary_row[metric_name + "_mean"] = float(
                mean_value
            )

            summary_row[metric_name + "_std"] = float(
                std_value
            )

        summary_results.append(summary_row)

    return per_image_results, summary_results


# ============================================================
# 8. 保存 CSV 评价结果
# ============================================================

def save_csv_results(per_image_results, summary_results):
    """
    保存两份评价数据文件。

    文件一：
        per_image_metrics.csv
        保存每种方法在每张测试图像上的具体指标。

    文件二：
        summary_metrics.csv
        保存每种方法的平均值和总体标准差。

    使用 utf-8-sig 编码，方便使用 Excel 打开中文环境下的文件。
    """

    # --------------------------------------------------------
    # 保存逐图像评价结果
    # --------------------------------------------------------

    per_image_path = (
        METRICS_DIR / "per_image_metrics.csv"
    )

    with open(
        per_image_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=per_image_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(per_image_results)

    # --------------------------------------------------------
    # 保存方法汇总评价结果
    # --------------------------------------------------------

    summary_path = (
        METRICS_DIR / "summary_metrics.csv"
    )

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(summary_results)

    return per_image_path, summary_path


# ============================================================
# 9. 在控制台输出各方法的汇总评价结果
# ============================================================

def print_summary(summary_results):
    """
    将所有方法的平均评价指标和标准差输出到控制台。

    输出内容：
        方法名称
        MSE 平均值 ± 标准差
        PSNR 平均值 ± 标准差
        SSIM 平均值 ± 标准差
        信息熵平均值 ± 标准差

    这些数据可以直接用于实验结果分析。
    """

    print("\n" + "=" * 115)
    print("各方法统一评价结果汇总")
    print("=" * 115)

    header = (
        f"{'方法名称':<25}"
        f"{'MSE(mean±std)':<24}"
        f"{'PSNR(dB)(mean±std)':<27}"
        f"{'SSIM(mean±std)':<24}"
        f"{'Entropy(mean±std)':<24}"
    )

    print(header)
    print("-" * 115)

    for row in summary_results:

        mse_text = (
            f"{row['MSE_mean']:.4f} ± "
            f"{row['MSE_std']:.4f}"
        )

        psnr_text = (
            f"{row['PSNR_dB_mean']:.4f} ± "
            f"{row['PSNR_dB_std']:.4f}"
        )

        ssim_text = (
            f"{row['SSIM_RGB_mean']:.6f} ± "
            f"{row['SSIM_RGB_std']:.6f}"
        )

        entropy_text = (
            f"{row['Entropy_bits_mean']:.4f} ± "
            f"{row['Entropy_bits_std']:.4f}"
        )

        print(
            f"{row['method']:<25}"
            f"{mse_text:<24}"
            f"{psnr_text:<27}"
            f"{ssim_text:<24}"
            f"{entropy_text:<24}"
        )

    print("-" * 115)


# ============================================================
# 10. 记录实验运行环境
# ============================================================

def save_environment():
    """
    将本次评价程序使用的软件环境和评价设置保存到文件。

    记录内容：
        Python 版本
        NumPy 版本
        OpenCV 版本
        scikit-image 版本
        测试图像列表
        SSIM 计算方式
        平均值和标准差的统计方式
    """

    environment_text = (
        f"Python: {sys.version}\n"
        f"NumPy: {np.__version__}\n"
        f"OpenCV: {cv2.__version__}\n"
        f"scikit-image: {skimage.__version__}\n"
        f"Samples: {IMAGE_IDS}\n"
        f"Methods: {METHODS}\n"
        f"Data range: {DATA_RANGE}\n"
        f"SSIM: structural_similarity("
        f"channel_axis=-1, data_range=255)\n"
        f"Aggregation: mean +/- population standard "
        f"deviation (ddof=0)\n"
    )

    environment_path = (
        METRICS_DIR / "run_environment.txt"
    )

    environment_path.write_text(
        environment_text,
        encoding="utf-8"
    )

    return environment_path


# ============================================================
# 11. 主程序入口
# ============================================================

def main():

    # 第一步：检查实验数据完整性。
    check_data()

    # 第二步：计算全部方法的评价指标。
    per_image_results, summary_results = (
        evaluate_all_methods()
    )

    # 第三步：保存评价结果 CSV 文件。
    per_image_path, summary_path = save_csv_results(
        per_image_results,
        summary_results
    )

    # 第四步：在控制台输出具体汇总数据。
    print_summary(summary_results)

    # 第五步：记录实验环境。
    environment_path = save_environment()

    # 第六步：输出结果文件位置。
    print("\n" + "=" * 75)
    print("评价任务完成！")
    print("=" * 75)

    print(f"逐图像评价数据：{per_image_path}")
    print(f"方法汇总评价数据：{summary_path}")
    print(f"实验环境记录：{environment_path}")

    print(
        f"\n本次共评价 {len(METHODS)} 种方法，"
        f"每种方法使用 {len(IMAGE_IDS)} 张测试图像。"
    )

    print(
        f"总评价图像数量："
        f"{len(METHODS) * len(IMAGE_IDS)}"
    )


if __name__ == "__main__":
    main()
