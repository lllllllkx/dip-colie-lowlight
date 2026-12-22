# 基于 CoLIE 的低照度图像增强：CPU 复现、传统方法对比与噪声感知前处理改进

数字图像处理课程设计（暨南大学 物联网工程）的**代码与实验数据归档**，配套课程设计报告的支撑材料。

工作分四层：

1. 把官方 [CoLIE](https://github.com/ctom2/colie)（CVPR 2024，单图自监督低照度增强）从 CUDA 适配到 **纯 CPU**，跑通并固定基线；
2. 在同一份配对数据上实现 4 种**传统增强方法**（Gamma / HE / CLAHE / 简化 MSR-Retinex）作对照；
3. 提出一种**噪声感知的亮度自适应前处理**（暗部权重 D × 局部高频响应权重 Q + 边缘保持滤波），把它插在 CoLIE 之前；
4. 用**统一评价脚本 + Wilcoxon 符号秩检验（Holm 校正）**做定量对比，并补充**噪声鲁棒性**与**CPU 效率**实验。

> 结论先行：在 LOL v1 的 10 张固定测试图上，前处理组（C3GT）与不改动的直通基线（C0）在 PSNR 上差异**不显著**（13.960 vs 13.968 dB），SSIM 略低且显著；但在**椒盐噪声**条件下 C3GT 的 SSIM 明显更高（0.02 噪声：0.596 vs 0.525）。也就是说，这套前处理的价值不在"提亮更准"，而在"噪声下更稳"。报告中对这一点做了完整的证伪与讨论，而不是只报喜。

---

## 1. 仓库里有什么

```
.
├─ modules/                     # 全部实验代码（28 个 Python 文件）
│  ├─ a_colie_cpu/              # A：CPU 版 CoLIE（5 处 .cuda() → .cpu()）
│  ├─ a_colie_official/         # A：原版 CoLIE，保留 CUDA 逻辑与 LICENSE（仅作对照）
│  ├─ b_traditional/            # B：Gamma / HE / CLAHE / 简化 MSR-Retinex 统一实现
│  ├─ c_improved/               # C：噪声感知前处理 + 六组结果自测
│  ├─ d_evaluation/             # D：统一评价、显著性检验、绘图
│  └─ e_robustness/             # E：噪声生成、鲁棒性、椒盐诊断、效率基准、结果合并
├─ data/
│  ├─ low/                      # 10 张测试低照度图（LOL v1 测试集抽定编号）
│  └─ high/                     # 同名 10 张正常曝光参考图
├─ results/                     # 已交付的实验结果（见第 4 节）
│  ├─ D_evaluation/             # 12 种方法的逐图/汇总指标、显著性检验、4 张指标图
│  ├─ B_traditional/            # 传统方法的指标 CSV、参数记录表、2 张对比图
│  ├─ C_improved/               # 六组 PSNR/SSIM 表、2 张对比图
│  ├─ E2/  E2_diagnostics/      # 噪声鲁棒性：配置、逐图指标、汇总、日志、4 张曲线图
│  ├─ efficiency_cpu_monitor_rerun/  # CPU 运行时/内存/CPU 占用与 2 张效率图
│  └─ archive_cpu/              # 两轮效率测试的历史指标（留档）
├─ Setup_CoLIE_CPU.bat          # 一键环境配置（Windows）
├─ requirements.txt
└─ README_提交清单.md            # 原始工程说明（含逐文件运行入口与遗留问题）
```

全部内容约 **116 个文件 / 15 MB**。原始提交包为 1185 个文件、530 MB，其中 948 张逐图结果 PNG（约 469 MB）与开发集、合成噪声数据未收录，理由见第 6 节。

---

## 2. 快速开始

环境：**Python 3.10**，PyTorch 2.3.1 的 CPU wheel，Windows / Linux 均可（脚本以 PowerShell 与 Python 跨平台为主；`.bat` 仅 Windows）。

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python modules/e_robustness/check_e2_environment.py   # 自检：版本 + CPU 模式
```

Windows 下也可以直接双击 `Setup_CoLIE_CPU.bat`，它会依次完成：检查/安装 Python 3.10 → 建 venv → 安装固定版本依赖 → 按 GitHub API 取 `ctom2/colie` 的 commit SHA 下载**固定版本**源码 → 生成 `colie_cpu` 且把 `.cuda()` 全部替换为 `.cpu()` → 校验版本与 CPU 模式 → `pip freeze` 写入 `environment-lock.txt` → 跑一遍官方示例参数 demo。

> 固定 commit 而不是 `main`，是为了让"复现"这件事本身可重复：上游一改代码，结果就漂了。

---

## 3. 主要运行入口

以下命令均在仓库根目录执行，代码内所有路径都从根目录解析，不含本机绝对路径。

```powershell
# A：CPU 版 CoLIE 重跑基线（默认读 data/low，写 results/A_CoLIE）
python modules/a_colie_cpu/colie.py --alpha 1 --beta 20 --gamma 8 --delta 5

# B：传统方法（27 张开发图选参 + 10 张测试图评价，输出带时间戳目录）
python modules/b_traditional/traditional_enhancement.py

# C：噪声感知前处理 + 六组自测
python modules/c_improved/preprocess.py
python modules/c_improved/evaluate_test.py

# D：统一评价 → 显著性检验 → 作图
python modules/d_evaluation/evaluate_all.py
python modules/d_evaluation/significance_test.py
python modules/d_evaluation/make_figures.py

# E：噪声数据 → 三种方法鲁棒性 → 合并 → 效率基准
python modules/e_robustness/generate_noise_dataset.py --output-dir data/synthetic_noise_regenerated
python modules/e_robustness/run_robustness.py --method C0_CoLIE       --output-dir results/E2_new/C0
python modules/e_robustness/run_robustness.py --method C1_Fixed       --output-dir results/E2_new/C1
python modules/e_robustness/run_robustness.py --method C3GT_Proposed  --output-dir results/E2_new/C3GT
python modules/e_robustness/merge_robustness_runs.py --run-dirs results/E2_new/C0 results/E2_new/C1 results/E2_new/C3GT --output-dir results/E2_new/combined
python modules/e_robustness/diagnose_salt_pepper.py --output-dir results/E2_diagnostics/salt_pepper_new
python modules/e_robustness/benchmark_efficiency_review.py --output-dir results/efficiency_review_new
```

单个脚本的参数说明见各文件头部的 docstring；`README_提交清单.md` 保留了原始工程对每个入口的完整描述。

---

## 4. 实验设置与结果

### 4.1 数据与评价口径

- 数据：**LOL v1** 配对数据。27 对图作开发集（选参），10 对图作固定测试集，编号 **1, 22, 23, 55, 79, 111, 146, 179, 493, 547**。
- 指标：PSNR / MSE（RGB，0–255 尺度）、SSIM（11×11 高斯窗，σ=1.5，RGB 三通道均值）、图像熵（8 bit 灰度）。灰度的均值、全局熵、极端灰度占比（<5 与 >250）用于传统方法的失效分析。
- 显著性：n=10 的配对样本，Wilcoxon 符号秩检验 + Holm 校正（`results/D_evaluation/metrics/significance_ablation_vs_C0.csv`）。
- 基线：`C0_passthrough` 即"前处理不做任何事、直接进 CoLIE"，所有消融变体都与它比；这样比较的是**前处理本身的增量**，而不是"有没有 CoLIE"。

### 4.2 12 种方法的定量结果（10 张固定测试图）

数据源：`results/D_evaluation/metrics/summary_metrics.csv`，图：`results/D_evaluation/figures/psnr_all.png`、`ssim_all.png`。

| 方法 | 说明 | PSNR↑ | SSIM↑ | MSE↓ | 熵 |
|---|---|---|---|---|---|
| Input_Low | 输入低照度图 | 7.207 | 0.205 | 14295.3 | 4.87 |
| A_CoLIE | CPU 版 CoLIE 基线 | 13.963 | 0.5174 | 4852.5 | 6.80 |
| B_Gamma | Gamma 校正（开发集选参） | **16.539** | 0.4648 | **1752.7** | 6.44 |
| B_HE | 全局直方图均衡 | 15.733 | 0.4209 | 1845.4 | 7.61 |
| B_CLAHE | 限制对比度自适应直方图均衡 | 14.874 | 0.4736 | 3114.6 | 7.33 |
| B_MSR_Retinex | V 分量上的简化多尺度 Retinex | 15.428 | 0.5069 | 2221.1 | 6.78 |
| C0_passthrough | 直通（消融基线） | 13.968 | **0.5175** | 4847.4 | 6.80 |
| C1_fixed | 仅暗部权重 D，固定阈值 T=0.5 | 15.026 | 0.4230 | 3472.9 | 6.92 |
| C2_brightness | 仅亮度通道加权 | 13.734 | 0.4474 | 4340.2 | 6.78 |
| C3_joint_bilateral | D×Q 联合权重 + 双边滤波 | 14.156 | 0.4883 | 4203.3 | 6.88 |
| C3G_guided_T05 | 联合权重 + 引导滤波（r=5, ε=0.02, T=0.5） | 14.060 | 0.4924 | 4194.2 | 6.88 |
| C3GT_guided_T005 | 联合权重 + 引导滤波（r=15, ε=0.05, T=0.05） | 13.960 | 0.5080 | 4831.0 | 6.80 |

几个值得说的点：

- **PSNR 最高的不是深度模型，而是 Gamma**（16.54 dB）。原因是 LOL v1 的参考图整体偏暗、对比度低，全局亮度的单调映射更容易在逐像素误差上占便宜；这恰恰说明单看 PSNR 会误判低照度增强的质量，所以 SSIM、熵和视觉对比要一起看。
- CoLIE 类方法的 MSE 方差远大于传统方法（PSNR 标准差约 5.7 dB vs 2.7 dB），说明它对不同场景的适配能力差异大，个别图很好、个别图很差——`results/B_traditional/可视化对比图/` 与 `results/C_improved/可视化对比图/` 中的 `1_对比.png`、`23_对比.png`、`146_对比.png` 覆盖了"好/中/差"三种典型情况。

### 4.3 消融与显著性检验

数据源：`results/D_evaluation/metrics/significance_ablation_vs_C0.csv`，图：`ablation_psnr.png`、`ablation_ssim.png`。

| 对比（vs C0） | ΔPSNR (dB) | p (Holm) | ΔSSIM | p (Holm) |
|---|---|---|---|---|
| C1_fixed | +1.058 | 1.000（不显著） | −0.0944 | **0.039（显著下降）** |
| C2_brightness | −0.234 | 1.000 | −0.0701 | **0.039（显著下降）** |
| C3_joint_bilateral | +0.188 | 1.000 | −0.0291 | 0.066（不显著） |
| C3G_guided_T05 | +0.091 | 1.000 | −0.0250 | 0.094（不显著） |
| C3GT_guided_T005 | −0.008 | 1.000 | −0.0095 | **0.039（显著下降）** |

**诚实结论**：前处理在 PSNR 上的任何"提升"都没有通过显著性检验（n=10，Holm 校正后 p 均为 1.0）；结构相似度上，加入前处理的几组反而一致地**小幅下降**——即前处理改变了 CoLIE 的输入分布，让它偏离了在正常曝光数据上学到的先验。C3GT 用更小的阈值 T=0.05 把干预压到接近"关闭"，因此几乎与 C0 等价（−0.008 dB / −0.0095 SSIM），这也是它能保留"无副作用"性质的原因。

### 4.4 噪声鲁棒性

数据源：`results/E2/combined/metrics/robustness_summary.csv`，图：`results/E2/combined/figures/{gaussian,salt_pepper}_{psnr,ssim}.png`。三组方法在相同噪声图上的表现：

| 噪声 | 强度 | C0 PSNR / SSIM | C1 PSNR / SSIM | C3GT PSNR / SSIM |
|---|---|---|---|---|
| 高斯 | σ=0 | 20.64 / 0.8656 | 20.91 / 0.8165 | 20.60 / 0.8570 |
| 高斯 | σ=10 | 18.69 / 0.4211 | **19.28** / **0.4432** | 18.67 / 0.4167 |
| 高斯 | σ=15 | 17.45 / 0.3101 | **18.17** / **0.3263** | 17.45 / 0.3065 |
| 椒盐 | 0.01 | 18.16 / 0.6655 | 18.34 / 0.6480 | **18.41** / **0.7124** |
| 椒盐 | 0.02 | 16.96 / 0.5248 | 17.20 / 0.5219 | **17.36** / **0.5960** |

- 高斯噪声下 **C1（固定阈值版本）** 全面占优：它把暗区整体抬高，抑制了高斯噪声在暗部的相对放大。
- 椒盐噪声下 **C3GT** 的 SSIM 优势明显（0.02 强度：0.596 vs C0 的 0.525，约 +0.071），PSNR 也小幅领先。这与前处理的动机一致：高频响应权重 Q 用 MAD（1.4826 倍稳健尺度）判局部异常，把孤立亮点/黑点识别出来并抑制后再交给 CoLIE。
- 代价是低噪声强度（σ=0）时 C3GT 的 SSIM 略低于 C0（0.857 vs 0.866）：前处理不是无损的。

### 4.5 CPU 计算效率

数据源：`results/efficiency_cpu_monitor_rerun/metrics/Table3_CPU_Efficiency_review.csv`，图：`Fig8_CPU_Runtime_vs_Resolution_review.png`、`Fig8b_Runtime_CV_review.png`。协议：每种方法 × 两种分辨率（600×400 / 1200×800）各 9 次，记录预处理、CoLIE、端到端耗时、峰值 RSS、进程树 CPU 占用。

| 分辨率 | 方法 | 端到端均值 (s) | CV (%) | 峰值内存 (MB) |
|---|---|---|---|---|
| 600×400 | C0_CoLIE | 90.41 ± 2.46 | 2.72 | 927 |
| 600×400 | C1_Fixed | 94.65 ± 4.96 | 5.24 | 978 |
| 600×400 | C3GT_Proposed | 93.32 ± 3.61 | 3.87 | 978 |
| 1200×800 | C0_CoLIE | 91.28 ± 2.26 | 2.47 | 947 |
| 1200×800 | C3GT_Proposed | 96.73 ± 2.47 | 2.55 | 1030 |

- CoLIE 是 100 epoch 的逐图优化（参数 `down_size=256, window=1, L=0.5`），**单张约 90 秒是主导开销**；分辨率翻 4 倍后端到端几乎不变，因为瓶颈在固定 epoch 数的优化循环，而不在像素数。
- 前处理的增量很小：600×400 下 2.0 s、1200×800 下 4.8 s（约为 CoLIE 的 2%–5%），内存增加约 50–80 MB。
- 因此"改进方法更贵"这个担心在本方案里不成立——真正的成本来自 CoLIE 本身，工程上要提速应改 epoch 数或换 GPU，而不是优化前处理。

---

## 5. 报告章节 → 仓库位置

| 报告章节 | 对应代码 | 对应数据/图 |
|---|---|---|
| 1.3 复现环境与基线设置 | `Setup_CoLIE_CPU.bat`、`modules/a_colie_cpu/`、`modules/a_colie_official/`、`requirements.txt` | `results/archive_cpu/` |
| 2.1 方法原理与统一实现 | `modules/b_traditional/traditional_enhancement.py` | — |
| 2.2 实验设计与工作流程 | 同上（开发集选参、40 种设置、210 条逐图记录） | `results/B_traditional/处理结果数据/开发集-各方法参数记录表.csv`、`逐图指标.csv` |
| 3.1 原版 CoLIE 框架 | `modules/a_colie_official/` | — |
| 3.2–3.3 噪声感知前处理（D、Q、W、边缘保持） | `modules/c_improved/preprocess.py` | — |
| 3.4 新模块实现与六组自测 | `modules/c_improved/evaluate_test.py` | `results/C_improved/C_selfcheck/eval_results_test.csv`、`03_测试集结果/psnr及ssim指标.xls` |
| 4.1 CoLIE 基线复现 | `modules/a_colie_cpu/colie.py` | `results/D_evaluation/metrics/summary_metrics.csv`（A_CoLIE 行） |
| 4.2 传统方法对比 | `modules/b_traditional/` | `results/B_traditional/处理结果数据/各方法指标数据汇总.csv`、`灰度直方图数据.csv`、`可视化对比图/` |
| 4.3 定量评价 | `modules/d_evaluation/evaluate_all.py` | `results/D_evaluation/metrics/{per_image_metrics,summary_metrics}.csv`、`figures/{psnr_all,ssim_all}.png` |
| 4.4 消融实验 + 显著性检验 | `modules/d_evaluation/significance_test.py` | `results/D_evaluation/metrics/significance_ablation_vs_C0.csv`、`figures/{ablation_psnr,ablation_ssim}.png` |
| 4.5 噪声鲁棒性评价 | `modules/e_robustness/{generate_noise_dataset,run_robustness,merge_robustness_runs,diagnose_salt_pepper}.py` | `results/E2/combined/`、`results/E2_diagnostics/salt_pepper/` |
| 4.6 计算效率分析 | `modules/e_robustness/{benchmark_efficiency,benchmark_efficiency_review}.py` | `results/efficiency_cpu_monitor_rerun/` |

---

## 6. 未收录的内容与原因

| 未收录 | 体量 | 原因 |
|---|---|---|
| `results/**` 下 948 张逐图结果 PNG | ≈469 MB | 每张图都能由 `modules/` 中的脚本 + `data/low` 重跑得到，属于可再生成的中间产物 |
| `data/dev/`（27 对开发图） | 19 MB | 用于选参，测试链路不需要；如复现选参过程可从 LOL v1 按编号取 |
| `data/synthetic_noise/`（82 个文件） | 32.5 MB | 已随附生成脚本与配置，`generate_noise_dataset.py` 可完全重建（随机种子记录在 `records/`） |
| `results/E2_diagnostics/` 诊断图 | 7 MB | 诊断用中间图，数值结论已保留在 `diagnostic_summary.csv` |
| `PATH_CHANGES.md` | — | 原始提交包中声明但未实际随附该文件，故本仓库不收录；路径改动说明见下方"已知差异" |
| 课程设计报告、团队操作手册、实验指导书（.docx） | — | 课程作业文档，不在公开仓库范围内 |

**已知差异/遗留问题**（来自原工程说明，按"不改代码功能"原则保留原状）：

1. `modules/c_improved/preprocess.py` 第 81、83 行沿用 `skimage.filters.median(..., square=k)` 旧写法，在 scikit-image 0.24 下 API 不兼容；`e_robustness` 侧自带兼容包装，所以 E 的 C3GT 链路实际跑通。本机环境未装 scikit-image 时，前处理走的是**局部均值近似分支**，报告中的 C3GT 结果即该分支产出。
2. `merge_efficiency_monitor_rerun.py` 合并两轮历史 CSV 时字段不一致会报错（旧表缺 `process_tree_sample_count` 等），最终汇总结果已固化在 `results/efficiency_cpu_monitor_rerun/`。
3. `a_colie_official/` 保留原始 `.cuda()` 逻辑，仅作代码对照；CPU 运行请用 `a_colie_cpu/`。

---

## 7. 参考与致谢

- CoLIE 原项目：<https://github.com/ctom2/colie>（本项目 `modules/a_colie_official/` 保留其 LICENSE，遵循原许可）
- 数据集：LOL v1（LOw-Light dataset）
- 课程：暨南大学 智能科学与工程学院 / 物联网工程《数字图像处理》课程设计

如果这个仓库里的代码或数据对你的复现 / 实验有帮助，欢迎开 issue 讨论——尤其是"前处理在 PSNR 上不显著、只在椒盐噪声下有增益"这类负结果，我更希望有人来一起验证或反驳。
