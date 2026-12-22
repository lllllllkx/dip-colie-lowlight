# 数字图像处理课程设计：A–E 整合工程

本工程由原始 A–E 文件独立复制整理而成，原始目录未修改。所有默认输入、输出和跨模块引用均从工程根目录定位，不依赖原电脑上的绝对路径，也不要求从某个固定工作目录启动。

## 1. 工程结构

```text
DIP_Curriculum_Design/
├─ data/                         # 全局共享图片资源
│  ├─ low/                       # 10 张测试低照度图
│  ├─ high/                      # 与 low 同名的 10 张正常曝光参考图
│  ├─ dev/low/                   # 27 张开发集低照度图
│  ├─ dev/high/                  # 27 张开发集参考图
│  └─ synthetic_noise/           # E 部分合成噪声图、清单和生成配置
├─ modules/
│  ├─ a_colie_cpu/               # A：CPU 版 CoLIE 及 5 个依赖模块
│  ├─ a_colie_official/          # A：原版 CoLIE（保留 CUDA 逻辑和 LICENSE）
│  ├─ b_traditional/             # B：Gamma、HE、CLAHE、MSR-Retinex
│  ├─ c_improved/                # C：预处理与六组结果自测
│  ├─ d_evaluation/              # D：统一评价、显著性检验、绘图
│  └─ e_robustness/              # E：噪声生成、鲁棒性、诊断、效率及合并脚本
├─ results/                      # A–E 已交付实验结果及统一输出根目录
│  ├─ B_traditional/             # B 完整成品；重跑时新增时间戳子目录
│  │  ├─ 处理结果数据/           # 指标 CSV、直方图数据、参数记录与直方图
│  │  ├─ 可视化对比图/           # 开发集 6 张、测试集 6 张
│  │  ├─ 开发集/                 # 5 类图像，各 27 张
│  │  └─ 测试集/                 # 5 类图像，各 15 张
│  ├─ C_improved/                # C 完整成品与自测/预处理输出
│  │  ├─ 03_测试集结果/          # 六组结果及 psnr及ssim指标.xls
│  │  ├─ 04_可视化对比图/        # 10 张对比图
│  │  └─ C_selfcheck/            # 六组 PSNR/SSIM 自查表
│  ├─ D_evaluation/              # D 统一评价的完整产物
│  │  ├─ Input_Low/、A_CoLIE/、B_*/、C*/  # 12 种方法结果图
│  │  ├─ metrics/                # 逐图指标、汇总和显著性结果
│  │  └─ figures/                # 6 张汇总/对比图
│  ├─ E2/、E2_diagnostics/、archive_cpu/、efficiency_cpu_monitor_rerun/
│  │                             # E 鲁棒性与效率实验结果
├─ requirements.txt
├─ PATH_CHANGES.md               # 逐 Python 文件的路径修改位置
└─ README.md
```

跨模块调用保持为：`E → modules/a_colie_cpu` 和 `E → modules/c_improved`。D 读取 `data/high` 与 `results/D_evaluation`，并将指标、图表写回 `results/D_evaluation/metrics|figures`；C 自测读取 `data/high` 与 `results/D_evaluation` 的六组结果，写入 `results/C_improved/C_selfcheck`。原工程中完全相同的 D/records、E/vendor 代码未重复复制。

## 2. 环境准备

建议使用 Python 3.10，在工程根目录执行：

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python modules/e_robustness/check_e2_environment.py
```

## 3. 主要运行入口

以下命令均在工程根目录执行，无需修改代码中的路径。

### A：CoLIE

```powershell
python modules/a_colie_cpu/colie.py --alpha 1 --beta 20 --gamma 8 --delta 5
```

默认读取 `data/low`，写入 `results/A_CoLIE`。原版入口为 `modules/a_colie_official/colie.py`，其 CUDA 要求保持原样。

### B：传统增强

```powershell
python modules/b_traditional/traditional_enhancement.py
```

自动读取 `data/dev` 和 `data/low|high`，在 `results/B_traditional/` 下创建带时间戳的 `<B传统增强结果_时间戳>/` 结果目录。

### C：预处理与自测

```powershell
python modules/c_improved/preprocess.py
python modules/c_improved/evaluate_test.py
```

默认预处理输入为 `data/low`，输出为 `results/C_improved/C_preprocessed`（可用 `--input_folder`、`--output_folder` 覆盖）。自测读取 `data/high` 和 `results/D_evaluation` 中六组已有结果，写入 `results/C_improved/C_selfcheck/eval_results_test.csv`。独立预处理入口的原有关联问题见第 4 节。

### D：评价、显著性和图表

```powershell
python modules/d_evaluation/evaluate_all.py
python modules/d_evaluation/significance_test.py
python modules/d_evaluation/make_figures.py
```

读取 `results/D_evaluation/` 下的 12 种方法结果；指标写入 `results/D_evaluation/metrics/`，图表写入 `results/D_evaluation/figures/`。三个脚本无需额外路径参数即可直接运行。

### E：噪声、鲁棒性和效率

重新生成一份噪声数据（不覆盖随包数据）：

```powershell
python modules/e_robustness/generate_noise_dataset.py --output-dir data/synthetic_noise_regenerated
```

分别运行三种方法并合并：

```powershell
python modules/e_robustness/run_robustness.py --method C0_CoLIE --output-dir results/E2_new/C0
python modules/e_robustness/run_robustness.py --method C1_Fixed --output-dir results/E2_new/C1
python modules/e_robustness/run_robustness.py --method C3GT_Proposed --output-dir results/E2_new/C3GT
python modules/e_robustness/merge_robustness_runs.py --run-dirs results/E2_new/C0 results/E2_new/C1 results/E2_new/C3GT --output-dir results/E2_new/combined
```

其他入口：

```powershell
python modules/e_robustness/diagnose_salt_pepper.py --output-dir results/E2_diagnostics/salt_pepper_new
python modules/e_robustness/benchmark_efficiency.py --output-dir results/efficiency_new
python modules/e_robustness/benchmark_efficiency_review.py --output-dir results/efficiency_review_new
python modules/e_robustness/test_process_tree_monitor.py
```

## 4. 原项目中保留的非路径问题

按照“除路径相关修改外不改变代码功能”的要求，下列原有问题没有擅自修复：

1. `modules/c_improved/preprocess.py` 第 81、83 行仍使用原来的 `skimage.filters.median(..., square=k)` 写法；在 scikit-image 0.24 中会出现参数 API 不兼容。E 的鲁棒性和诊断脚本原本就带有兼容包装，因此 E 的 C3GT 链路已实际运行通过。此问题不是文件找不到或路径错误。
2. `merge_efficiency_monitor_rerun.py` 合并随包的两份历史 CSV 时，旧表缺少新表中的 `process_tree_sample_count`、`process_tree_max_process_count` 字段，原脚本会报字段不一致。既有最终汇总结果仍保留在 `results/efficiency_cpu_monitor_rerun`。
3. `a_colie_official` 保留原始 `.cuda()` 逻辑，需要兼容的 CUDA/PyTorch 环境；CPU 使用 `a_colie_cpu`。

## 5. 已做验证

- 28 个 Python 文件全部通过语法解析；代码中未再检出本地盘符绝对路径或旧 `vendor` 引用。
- B 默认流程完整运行：27 张开发图、10 张测试图，新结果落入 `results/B_traditional/` 下的时间戳目录。
- D 完整运行：12 种方法 × 10 张图，显著性检验和 6 张图表均成功生成到 `results/D_evaluation/`。
- C 六组自测均成功读取 `results/D_evaluation` 中的 10 张图，输出到 `results/C_improved/C_selfcheck/`。
- E 的 C3GT→CoLIE 链路、210 条鲁棒性记录合并、噪声生成、椒盐诊断、两套效率测试及进程树监控均已运行验证。
- 211 条抽检/新增结果记录的图片路径均为工程相对路径，且对应文件实际存在。
- 补入的 B、C 原始成品共 298 个文件，与原始目录逐一核对哈希一致。
