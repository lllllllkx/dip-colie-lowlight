"""
数字图像处理课程设计——D 部分：配对显著性检验

用途：
1. 直接读取 D/metrics/per_image_metrics.csv；
2. 以 C0_passthrough（无预处理基线）为对照；
3. 对 C1、C2、C3、C3G、C3GT 五种消融配置进行逐图配对比较；
4. 对 MSE、PSNR、RGB SSIM、Entropy 四项指标分别进行双侧 Wilcoxon 符号秩检验；
5. 对全部 5×4=20 个检验的 P 值进行 Holm-Bonferroni 校正；
6. 输出逐项检验结果到 D/metrics/significance_ablation_vs_C0.csv。

运行方式：
    在 D 部分项目根目录执行：
        python code/significance_test.py

说明：
- 本脚本不重新计算图像指标，不修改 evaluate_all.py；
- 检验数据完全来自现有 per_image_metrics.csv；
- 同一 image 编号在不同方法间配对，不能按独立样本检验；
- 差值定义为“待比较方法 - C0_passthrough”；
- p 值为双侧检验，并对20项检验统一进行 Holm 校正。
"""

from pathlib import Path
import csv
import math
import sys

import numpy as np
from scipy.stats import wilcoxon


# ============================================================
# 1. 路径和检验设置
# ============================================================

BASE = Path(__file__).resolve().parents[2]
RESULT_DIR = BASE / "results" / "D_evaluation"
INPUT_CSV = RESULT_DIR / "metrics" / "per_image_metrics.csv"
OUTPUT_CSV = RESULT_DIR / "metrics" / "significance_ablation_vs_C0.csv"

# C0 为消融实验中的无预处理基线。
BASELINE_METHOD = "C0_passthrough"

# 与 C0 进行配对比较的五种前处理配置。
COMPARE_METHODS = [
    "C1_fixed",
    "C2_brightness",
    "C3_joint_bilateral",
    "C3G_guided_T05",
    "C3GT_guided_T005",
]

# 完全沿用 D/evaluate_all.py 中的四项指标字段名称。
METRICS = [
    "MSE",
    "PSNR_dB",
    "SSIM_RGB",
    "Entropy_bits",
]

ALPHA = 0.05

# 表格中的方向仅用于解释均值差，不改变双侧检验。
METRIC_DIRECTION = {
    "MSE": "越低通常越好",
    "PSNR_dB": "越高通常越好",
    "SSIM_RGB": "越高通常越好",
    "Entropy_bits": "不设单一优劣方向，需结合其他指标解释",
}


# ============================================================
# 2. 读取 D 部分逐图评价 CSV
# ============================================================

def load_per_image_metrics(csv_path):
    """读取 D 部分生成的逐图评价结果，并检查必要字段及重复记录。"""

    if not csv_path.exists():
        raise FileNotFoundError(
            f"未找到逐图评价文件：{csv_path}\n"
            "请先在工程根目录运行：python modules/d_evaluation/evaluate_all.py"
        )

    records = []
    required_columns = {"image", "method", *METRICS}

    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        actual_columns = set(reader.fieldnames or [])
        missing_columns = required_columns - actual_columns
        if missing_columns:
            raise ValueError(
                f"per_image_metrics.csv 缺少必要字段：{sorted(missing_columns)}"
            )

        for row in reader:
            image_name = row["image"].strip()
            method = row["method"].strip()

            if not image_name or not method:
                raise ValueError("CSV 中存在空的 image 或 method 字段。")

            item = {"image": image_name, "method": method}
            for metric in METRICS:
                try:
                    value = float(row[metric])
                except (TypeError, ValueError):
                    raise ValueError(
                        f"无法将指标转换为数值：image={image_name}, "
                        f"method={method}, metric={metric}, value={row[metric]}"
                    )

                if not math.isfinite(value):
                    raise ValueError(
                        f"指标中存在 NaN 或无穷值：{image_name}, {method}, {metric}"
                    )
                item[metric] = value

            records.append(item)

    if not records:
        raise ValueError("逐图评价 CSV 中没有数据记录。")

    # 检查同一图像、同一方法是否重复出现。
    seen = set()
    for row in records:
        key = (row["image"], row["method"])
        if key in seen:
            raise ValueError(f"发现重复记录：image={key[0]}, method={key[1]}")
        seen.add(key)

    return records


# ============================================================
# 3. 配对整理
# ============================================================

def build_paired_values(records, metric, baseline, comparison):
    """根据 image 文件名配对两个方法的逐图指标，确保配对样本一致。"""

    values = {}
    for row in records:
        method = row["method"]
        image_name = row["image"]
        values.setdefault(method, {})[image_name] = row[metric]

    if baseline not in values:
        raise ValueError(f"CSV 中不存在基线方法：{baseline}")
    if comparison not in values:
        raise ValueError(f"CSV 中不存在待比较方法：{comparison}")

    baseline_images = set(values[baseline])
    comparison_images = set(values[comparison])

    if baseline_images != comparison_images:
        missing_in_comparison = sorted(baseline_images - comparison_images)
        missing_in_baseline = sorted(comparison_images - baseline_images)
        raise ValueError(
            f"{baseline} 与 {comparison} 的测试图像不一致。\n"
            f"待比较方法缺少：{missing_in_comparison}\n"
            f"基线方法缺少：{missing_in_baseline}"
        )

    # 排序只为保证结果输出顺序稳定，真实配对依据是 image 文件名。
    image_names = sorted(baseline_images)
    baseline_values = np.asarray(
        [values[baseline][name] for name in image_names], dtype=np.float64
    )
    comparison_values = np.asarray(
        [values[comparison][name] for name in image_names], dtype=np.float64
    )

    return image_names, baseline_values, comparison_values


# ============================================================
# 4. Holm-Bonferroni 多重比较校正
# ============================================================

def holm_adjust(p_values):
    """计算 Holm-Bonferroni 校正后的 P 值，返回值与输入顺序一致。"""

    p_values = np.asarray(p_values, dtype=np.float64)
    m = len(p_values)

    if m == 0:
        return np.asarray([], dtype=np.float64)

    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0

    for rank, original_index in enumerate(order):
        multiplier = m - rank
        candidate = multiplier * p_values[original_index]
        running_max = max(running_max, candidate)
        adjusted[original_index] = min(running_max, 1.0)

    return adjusted


# ============================================================
# 5. 执行配对 Wilcoxon 符号秩检验
# ============================================================

def paired_wilcoxon(baseline_values, comparison_values):
    """执行双侧配对 Wilcoxon 符号秩检验，并返回检验统计量和 P 值。"""

    # 方向为“待比较方法 - 基线”。
    differences = comparison_values - baseline_values
    n_pairs = len(differences)
    n_nonzero = int(np.count_nonzero(differences))

    # 所有配对差值均为0时，两个方法在该指标上没有观察到差异。
    if n_nonzero == 0:
        return 0.0, 1.0, differences, n_pairs, n_nonzero

    result = wilcoxon(
        comparison_values,
        baseline_values,
        zero_method="wilcox",
        correction=False,
        alternative="two-sided",
        method="auto",
    )

    return (
        float(result.statistic),
        float(result.pvalue),
        differences,
        n_pairs,
        n_nonzero,
    )


# ============================================================
# 6. 主流程：五组消融配置 × 四项指标
# ============================================================

def main():
    records = load_per_image_metrics(INPUT_CSV)

    print("=" * 88)
    print("D 部分：消融实验配对显著性检验")
    print("=" * 88)
    print(f"输入文件：{INPUT_CSV}")
    print(f"基线方法：{BASELINE_METHOD}")
    print(f"待比较配置：{', '.join(COMPARE_METHODS)}")
    print("检验方法：双侧配对 Wilcoxon 符号秩检验")
    print("多重比较：对全部 20 项检验进行 Holm-Bonferroni 校正")

    raw_results = []

    for comparison in COMPARE_METHODS:
        for metric in METRICS:
            image_names, baseline_values, comparison_values = build_paired_values(
                records,
                metric,
                BASELINE_METHOD,
                comparison,
            )

            statistic, p_raw, differences, n_pairs, n_nonzero = paired_wilcoxon(
                baseline_values,
                comparison_values,
            )

            raw_results.append({
                "baseline": BASELINE_METHOD,
                "method": comparison,
                "metric": metric,
                "metric_direction": METRIC_DIRECTION[metric],
                "n_pairs": n_pairs,
                "n_nonzero_pairs": n_nonzero,
                "baseline_mean": float(np.mean(baseline_values)),
                "method_mean": float(np.mean(comparison_values)),
                "mean_diff_method_minus_baseline": float(np.mean(differences)),
                "median_diff_method_minus_baseline": float(np.median(differences)),
                "wilcoxon_statistic": statistic,
                "p_raw_two_sided": p_raw,
                "p_holm": np.nan,  # 完成全部检验后统一填入校正值。
                "significant_after_holm_0.05": "",
            })

            # 保存实际参与配对的图像数量，正常情况下应为10。
            if n_pairs != 10:
                print(
                    f"[提示] {comparison} / {metric} 使用了 {n_pairs} 对图像，"
                    "请确认是否与原始 D 部分测试集一致。"
                )

    # 统一对20个P值进行Holm校正，控制整组检验的家族错误率。
    adjusted_p = holm_adjust([row["p_raw_two_sided"] for row in raw_results])

    for row, p_adj in zip(raw_results, adjusted_p):
        row["p_holm"] = float(p_adj)
        row["significant_after_holm_0.05"] = "是" if p_adj < ALPHA else "否"

    # 保存结果 CSV。
    fieldnames = [
        "baseline",
        "method",
        "metric",
        "metric_direction",
        "n_pairs",
        "n_nonzero_pairs",
        "baseline_mean",
        "method_mean",
        "mean_diff_method_minus_baseline",
        "median_diff_method_minus_baseline",
        "wilcoxon_statistic",
        "p_raw_two_sided",
        "p_holm",
        "significant_after_holm_0.05",
    ]

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(raw_results)

    # 控制台简要输出。
    print("\n检验结果（差值 = 待比较方法 - C0）")
    print("-" * 100)
    print(
        f"{'方法':<26}{'指标':<15}{'平均差值':>14}"
        f"{'原始P值':>14}{'Holm校正P值':>16}{'校正后显著':>12}"
    )
    print("-" * 100)

    for row in raw_results:
        print(
            f"{row['method']:<26}"
            f"{row['metric']:<15}"
            f"{row['mean_diff_method_minus_baseline']:>14.6f}"
            f"{row['p_raw_two_sided']:>14.6f}"
            f"{row['p_holm']:>16.6f}"
            f"{row['significant_after_holm_0.05']:>12}"
        )

    print("-" * 100)
    print(f"结果已保存：{OUTPUT_CSV}")
    print(f"有效检验数：{len(raw_results)}")
    print(f"显著性水平：alpha = {ALPHA}")
    print("注意：是否显著以 Holm 校正后的 P 值为准，而不是原始 P 值。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"显著性检验失败：{exc}", file=sys.stderr)
        raise
