#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E section CPU-efficiency benchmark for C0 vs C1 vs C3GT.

Project paths:
  data/high/
  modules/a_colie_cpu/colie.py (+ its companion modules)
  modules/c_improved/preprocess.py
  modules/e_robustness/run_colie_seeded.py

Default protocol:
  3 naturally sorted source images x 3 resolutions x 3 methods x 2 repeats
  = 54 single-image CoLIE runs, epochs=100, CPU threads=1.

Each job is a fresh worker process. Peak memory is sampled for the worker and
its descendant processes, including the CoLIE/PyTorch process.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT = Path(__file__).resolve()
CODE_DIR = SCRIPT.parent
E_DIR = SCRIPT.parents[2]
DEFAULT_HIGH_DIR = E_DIR / "data" / "high"
DEFAULT_COLIE_DIR = E_DIR / "modules" / "a_colie_cpu"
DEFAULT_PREPROCESS = E_DIR / "modules" / "c_improved" / "preprocess.py"
DEFAULT_SEEDED_RUNNER = CODE_DIR / "run_colie_seeded.py"

METHODS = ("C0_CoLIE", "C1_Fixed", "C3GT_Proposed")
METHOD_CONFIGS: dict[str, dict[str, Any] | None] = {
    "C0_CoLIE": None,
    "C1_Fixed": {
        "mode": "fixed", "T": 0.5, "sigma_s": 10.0, "sigma_r": 0.10,
        "win": 15, "d_param": -1, "filter_type": "bilateral",
        "radius": 5, "eps": 0.02,
    },
    "C3GT_Proposed": {
        "mode": "joint", "T": 0.05, "sigma_s": 10.0, "sigma_r": 0.10,
        "win": 15, "d_param": -1, "filter_type": "guided",
        "radius": 15, "eps": 0.05,
    },
}


def natural_key(path: Path) -> list[Any]:
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def parse_resolution(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)x(\d+)", value.lower())
    if not match:
        raise argparse.ArgumentTypeError(f"分辨率格式应为 WIDTHxHEIGHT，例如 600x400：{value}")
    width, height = map(int, match.groups())
    if width < 64 or height < 64:
        raise argparse.ArgumentTypeError("分辨率宽和高都必须至少为 64 像素")
    return width, height


def load_rgb(path: Path):
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        arr = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"图像必须为 RGB 三通道：{path}")
    return arr


def save_rgb(arr, path: Path) -> None:
    import numpy as np
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8), mode="RGB").save(path, format="PNG")


def load_c3gt_module(script_path: Path):
    import importlib.util
    import numpy as np
    if not script_path.is_file():
        raise FileNotFoundError(f"缺少 C3GT 预处理代码：{script_path}")
    spec = importlib.util.spec_from_file_location("c3gt_efficiency_module", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 C3GT 预处理代码：{script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "preprocess_rgb"):
        raise AttributeError("preprocess.py 中没有 preprocess_rgb()")

    # Same API compatibility bridge as the E2 runner: keep the C3GT local
    # residual/MAD idea, while replacing obsolete skimage square= usage with
    # SciPy's compiled square median filter and reflect boundary handling.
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


def worker(config_path: Path) -> int:
    """One image/method/resolution/repeat, called as a separate Python process."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    method = config["method"]
    source_input = Path(config["prepared_input"]).resolve()
    colie_dir = Path(config["colie_dir"]).resolve()
    colie_script = colie_dir / "colie.py"
    wrapper = Path(config["seeded_runner"]).resolve()
    work_dir = Path(config["work_dir"]).resolve()
    input_dir = work_dir / "colie_input"
    output_dir = work_dir / "colie_output"
    log_path = work_dir / "colie.log"
    result_path = work_dir / "worker_result.json"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_filename = source_input.name
    staged_input = input_dir / sample_filename
    preprocess_seconds = 0.0

    try:
        if method == "C0_CoLIE":
            shutil.copy2(source_input, staged_input)
        else:
            # Count C3GT module import + image read + preprocessing + save as
            # pre-processing cost. This is the actual extra cost of the method.
            pre_start = time.perf_counter()
            import cv2
            cv2.setNumThreads(int(config["cpu_threads"]))
            module = load_c3gt_module(Path(config["preprocess_script"]))
            rgb = load_rgb(source_input)
            prep_cfg = METHOD_CONFIGS[method]
            processed, _intermediates = module.preprocess_rgb(
                rgb,
                mode=prep_cfg["mode"],
                T=prep_cfg["T"],
                sigma_s=prep_cfg["sigma_s"],
                sigma_r=prep_cfg["sigma_r"],
                win=prep_cfg["win"],
                d_param=prep_cfg["d_param"],
                filter_type=prep_cfg["filter_type"],
                radius=prep_cfg["radius"],
                eps=prep_cfg["eps"],
            )
            save_rgb(processed, staged_input)
            preprocess_seconds = time.perf_counter() - pre_start

        command = [
            sys.executable, str(wrapper),
            "--seed", str(config["seed"]),
            "--threads", str(config["cpu_threads"]),
            "--", str(colie_script),
            "--input_folder", str(input_dir),
            "--output_folder", str(output_dir),
            "--down_size", str(config["down_size"]),
            "--epochs", str(config["epochs"]),
            "--window", "1", "--L", "0.5",
            "--alpha", "1", "--beta", "20", "--gamma", "8", "--delta", "5",
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = str(config["cpu_threads"])
        env["MKL_NUM_THREADS"] = str(config["cpu_threads"])
        env["OPENBLAS_NUM_THREADS"] = str(config["cpu_threads"])
        env["NUMEXPR_NUM_THREADS"] = str(config["cpu_threads"])
        env["COLIE_E2_SEED"] = str(config["seed"])
        env["COLIE_E2_CPU_THREADS"] = str(config["cpu_threads"])

        colie_start = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as log_file:
            log_file.write("COMMAND: " + " ".join(command) + "\n")
            log_file.flush()
            completed = subprocess.run(
                command, cwd=str(colie_dir), env=env,
                stdout=log_file, stderr=subprocess.STDOUT,
                text=True, check=False,
            )
        colie_seconds = time.perf_counter() - colie_start
        if completed.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-5000:]
            raise RuntimeError(f"CoLIE 返回码={completed.returncode}。日志末尾：\n{tail}")

        result_image = output_dir / sample_filename
        if not result_image.is_file():
            possible = [p for p in output_dir.iterdir() if p.is_file()]
            if len(possible) != 1:
                raise FileNotFoundError(f"CoLIE 输出未找到 {sample_filename}，输出目录内容：{possible}")
            result_image = possible[0]

        result = {
            "method": method,
            "sample_id": config["sample_id"],
            "source_filename": config["source_filename"],
            "width": config["width"],
            "height": config["height"],
            "repeat": config["repeat"],
            "preprocess_seconds": preprocess_seconds,
            "colie_seconds": colie_seconds,
            "pipeline_seconds": preprocess_seconds + colie_seconds,
            "worker_pid": os.getpid(),
            "result_image": str(result_image),
        }
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except Exception as exc:
        error = {"error": str(exc), "traceback": traceback.format_exc()}
        result_path.write_text(json.dumps(error, ensure_ascii=False, indent=2), encoding="utf-8")
        print(error["traceback"], file=sys.stderr)
        return 1


def process_tree_rss_mb(pid: int, psutil_module) -> float:
    try:
        root = psutil_module.Process(pid)
        processes = [root] + root.children(recursive=True)
    except psutil_module.Error:
        return 0.0
    total = 0
    for proc in processes:
        try:
            total += proc.memory_info().rss
        except psutil_module.Error:
            pass
    return total / (1024.0 * 1024.0)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["method"], int(row["width"]), int(row["height"]))].append(row)
    summary = []
    for (method, width, height), values in sorted(groups.items(), key=lambda x: (x[0][1] * x[0][2], x[0][0])):
        def stats(key: str):
            data = [float(v[key]) for v in values]
            import numpy as np
            return float(np.mean(data)), float(np.std(data, ddof=0))
        prep_mean, prep_std = stats("preprocess_seconds")
        colie_mean, colie_std = stats("colie_seconds")
        pipeline_mean, pipeline_std = stats("pipeline_seconds")
        worker_mean, worker_std = stats("worker_elapsed_seconds")
        memory_mean, memory_std = stats("peak_rss_mb")
        summary.append({
            "method": method, "width": width, "height": height,
            "resolution": f"{width}x{height}", "pixel_count": width * height,
            "runs": len(values), "image_count": len({v['sample_id'] for v in values}),
            "repeats": len({int(v['repeat']) for v in values}),
            "preprocess_mean_s": prep_mean, "preprocess_std_s": prep_std,
            "colie_mean_s": colie_mean, "colie_std_s": colie_std,
            "pipeline_mean_s": pipeline_mean, "pipeline_std_s": pipeline_std,
            "worker_elapsed_mean_s": worker_mean, "worker_elapsed_std_s": worker_std,
            "peak_rss_mean_mb": memory_mean, "peak_rss_std_mb": memory_std,
            "peak_rss_max_mb": max(float(v["peak_rss_mb"]) for v in values),
        })
    return summary


def make_fig8(summary: list[dict[str, Any]], figures_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    for method in METHODS:
        rows = sorted([r for r in summary if r["method"] == method], key=lambda r: int(r["pixel_count"]))
        if not rows:
            continue
        x = [r["resolution"] for r in rows]
        y = [float(r["pipeline_mean_s"]) for r in rows]
        err = [float(r["pipeline_std_s"]) for r in rows]
        ax.errorbar(x, y, yerr=err, marker="o", markersize=6, capsize=4, linewidth=2, label=method)
    ax.set_xlabel("Input image resolution")
    ax.set_ylabel("Mean end-to-end processing time per image (s)")
    ax.set_title("CPU Runtime vs. Input Resolution")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "Fig8_CPU_Runtime_vs_Resolution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # A second figure helps explain where the additional time is spent.
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    resolutions = sorted({r["resolution"] for r in summary}, key=lambda s: int(s.split("x")[0]) * int(s.split("x")[1]))
    x_pos = list(range(len(resolutions)))
    bar_width = 0.23
    offsets = {"C0_CoLIE": -bar_width, "C1_Fixed": 0.0, "C3GT_Proposed": bar_width}
    for method in METHODS:
        selected = {r["resolution"]: r for r in summary if r["method"] == method}
        ys = [float(selected[res]["pipeline_mean_s"]) if res in selected else 0.0 for res in resolutions]
        ax.bar([x + offsets[method] for x in x_pos], ys, width=bar_width, label=method)
    ax.set_xticks(x_pos, resolutions)
    ax.set_xlabel("Input image resolution")
    ax.set_ylabel("Mean end-to-end processing time (s)")
    ax.set_title("Runtime Comparison by Resolution")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "Fig8b_Runtime_Bars.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def collect_environment(cpu_threads: int, epochs: int, down_size: int) -> dict[str, Any]:
    import numpy as np
    import psutil
    try:
        import torch
        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
    except Exception as exc:
        torch_version = f"IMPORT_ERROR: {exc}"
        cuda_available = None
    try:
        import cv2
        cv2_version = cv2.__version__
    except Exception as exc:
        cv2_version = f"IMPORT_ERROR: {exc}"
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "os": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 3),
        "python": sys.version,
        "numpy": np.__version__,
        "torch": str(torch_version),
        "cuda_available": cuda_available,
        "opencv": cv2_version,
        "cpu_threads": cpu_threads,
        "epochs": epochs,
        "down_size": down_size,
        "colie_parameters": {"window": 1, "L": 0.5, "alpha": 1, "beta": 20, "gamma": 8, "delta": 5},
        "C1_preprocess": METHOD_CONFIGS["C1_Fixed"],
        "C3GT_preprocess": METHOD_CONFIGS["C3GT_Proposed"],
        "memory_measurement": "sampled total RSS of worker + descendant processes at 0.1 s interval",
    }


def master(args: argparse.Namespace) -> int:
    import psutil
    from PIL import Image, ImageOps
    import numpy as np

    high_dir = args.high_dir.resolve()
    colie_dir = args.colie_dir.resolve()
    preprocess_script = args.preprocess_script.resolve()
    seeded_runner = args.seeded_runner.resolve()
    output_dir = args.output_dir.resolve()
    for label, path in (("data/high", high_dir), ("modules/a_colie_cpu", colie_dir), ("C3GT preprocess.py", preprocess_script), ("run_colie_seeded.py", seeded_runner)):
        if not path.exists():
            raise SystemExit(f"缺少{label}：{path}")
    if not (colie_dir / "colie.py").is_file():
        raise SystemExit(f"找不到 CoLIE 入口：{colie_dir / 'colie.py'}")
    if not output_dir.is_absolute():
        raise SystemExit("输出目录解析失败")
    if output_dir.exists():
        if args.overwrite:
            shutil.rmtree(output_dir)
        else:
            raise SystemExit(f"输出目录已存在：{output_dir}\n请更换 --output-dir，或确认后添加 --overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted([p for p in high_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}], key=natural_key)
    if args.max_images is not None:
        images = images[:args.max_images]
    if not images:
        raise FileNotFoundError(f"E/data/high 中没有可用图像：{high_dir}")
    if args.max_images is not None and args.max_images <= 0:
        raise ValueError("max-images 必须大于 0")

    # Prepare comparable low-light inputs once, outside the timed section.
    # Resize first, then apply gamma darkening consistently at every size.
    input_root = output_dir / "benchmark_inputs"
    selected_records = []
    for width, height in args.resolutions:
        for source in images:
            with Image.open(source) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                resized = im.resize((width, height), Image.Resampling.LANCZOS)
                arr = np.asarray(resized, dtype=np.float32) / 255.0
            dark = np.clip(np.power(arr, args.gamma), 0.0, 1.0)
            dark_u8 = np.floor(dark * 255.0 + 0.5).astype(np.uint8)
            prepared = input_root / f"{width}x{height}" / f"{source.stem}.png"
            prepared.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(dark_u8, mode="RGB").save(prepared, format="PNG")
            selected_records.append({"source": source, "prepared": prepared, "width": width, "height": height, "sample_id": source.stem})

    environment = collect_environment(args.cpu_threads, args.epochs, args.down_size)
    if str(environment.get("torch", "")).startswith("IMPORT_ERROR"):
        raise SystemExit(
            "当前 Python 环境无法导入 PyTorch。请先激活运行 E2 时使用的 .venv，"
            "并确认 torch==2.3.1 CPU 版本已安装。"
        )
    if environment.get("cuda_available") is True:
        raise SystemExit("当前 PyTorch 检测到 CUDA。请切换到项目 CPU-only 环境后再运行效率实验。")
    # Verify the NumPy <-> PyTorch bridge before starting any long jobs.
    try:
        import torch
        torch.from_numpy(np.zeros(1, dtype=np.float32))
    except Exception as exc:
        raise SystemExit(
            "NumPy/PyTorch 互操作检查失败，尚未启动效率实验。请检查 NumPy 与 PyTorch 版本。\n"
            f"具体错误：{exc}"
        ) from exc
    (output_dir / "records").mkdir(parents=True, exist_ok=True)
    (output_dir / "records" / "efficiency_environment.json").write_text(json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")
    protocol = {
        "high_dir": str(high_dir), "colie_dir": str(colie_dir), "preprocess_script": str(preprocess_script),
        "methods": list(args.methods), "source_images": [p.name for p in images],
        "resolutions": [f"{w}x{h}" for w, h in args.resolutions], "gamma": args.gamma,
        "repeats": args.repeats, "epochs": args.epochs, "down_size": args.down_size,
        "cpu_threads": args.cpu_threads, "seed": args.seed,
        "jobs_expected": len(images) * len(args.resolutions) * len(args.methods) * args.repeats,
        "timing_definition": "pipeline_seconds = preprocess_seconds + colie_seconds; worker_elapsed_seconds also includes worker startup/import overhead",
        "input_preparation": "normal RGB image -> resize -> gamma darkening; generated once outside timed run and reused for all methods",
    }
    (output_dir / "records" / "efficiency_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")

    total_jobs = int(protocol["jobs_expected"])
    print("=" * 76)
    print("E CPU Efficiency Benchmark: C0 vs C1 vs C3GT")
    print(f"Images: {[p.name for p in images]}")
    print(f"Resolutions: {protocol['resolutions']}")
    print(f"Methods: {args.methods}; repeats={args.repeats}; epochs={args.epochs}; CPU threads={args.cpu_threads}")
    print(f"Jobs: {total_jobs}")
    print(f"Output: {output_dir}")
    print("=" * 76)

    raw_rows: list[dict[str, Any]] = []
    raw_csv = output_dir / "metrics" / "runtime_per_image.csv"
    completed_jobs = 0
    for method in args.methods:
        for resolution_record in selected_records:
            for repeat in range(1, args.repeats + 1):
                completed_jobs += 1
                width = resolution_record["width"]
                height = resolution_record["height"]
                sample_id = resolution_record["sample_id"]
                job_name = f"{method}__{width}x{height}__{sample_id}__rep{repeat}"
                work_dir = output_dir / "work" / job_name
                work_dir.mkdir(parents=True, exist_ok=True)
                config = {
                    "method": method,
                    "sample_id": sample_id,
                    "source_filename": resolution_record["source"].name,
                    "prepared_input": str(resolution_record["prepared"]),
                    "width": width, "height": height, "repeat": repeat,
                    "colie_dir": str(colie_dir), "preprocess_script": str(preprocess_script),
                    "seeded_runner": str(seeded_runner), "work_dir": str(work_dir),
                    "epochs": args.epochs, "down_size": args.down_size,
                    "cpu_threads": args.cpu_threads,
                    "seed": args.seed,
                }
                config_path = work_dir / "worker_config.json"
                config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
                worker_log = work_dir / "worker.log"
                worker_env = os.environ.copy()
                worker_env["CUDA_VISIBLE_DEVICES"] = ""
                worker_env["OMP_NUM_THREADS"] = str(args.cpu_threads)
                worker_env["MKL_NUM_THREADS"] = str(args.cpu_threads)
                worker_env["OPENBLAS_NUM_THREADS"] = str(args.cpu_threads)
                worker_env["NUMEXPR_NUM_THREADS"] = str(args.cpu_threads)
                command = [sys.executable, str(SCRIPT), "--worker-config", str(config_path)]
                print(f"[{completed_jobs}/{total_jobs}] {method} | {width}x{height} | {sample_id} | repeat {repeat}", flush=True)
                worker_start = time.perf_counter()
                peak_rss = 0.0
                with worker_log.open("w", encoding="utf-8") as log_file:
                    process = subprocess.Popen(command, cwd=str(CODE_DIR), env=worker_env, stdout=log_file, stderr=subprocess.STDOUT)
                    while process.poll() is None:
                        peak_rss = max(peak_rss, process_tree_rss_mb(process.pid, psutil))
                        time.sleep(0.1)
                    return_code = process.returncode
                worker_elapsed = time.perf_counter() - worker_start
                if return_code != 0:
                    message = worker_log.read_text(encoding="utf-8", errors="replace")[-6000:]
                    raise RuntimeError(f"效率任务失败：{job_name}\n日志末尾：\n{message}")
                result_path = work_dir / "worker_result.json"
                if not result_path.is_file():
                    raise FileNotFoundError(f"工作进程未生成结果记录：{result_path}")
                result = json.loads(result_path.read_text(encoding="utf-8"))
                row = {
                    **result,
                    "peak_rss_mb": peak_rss,
                    "worker_elapsed_seconds": worker_elapsed,
                    "epochs": args.epochs,
                    "down_size": args.down_size,
                    "cpu_threads": args.cpu_threads,
                    "gamma_darkening": args.gamma,
                    "work_dir": str(work_dir),
                }
                raw_rows.append(row)
                write_csv(raw_csv, raw_rows)
                print(f"    prep={row['preprocess_seconds']:.2f}s | CoLIE={row['colie_seconds']:.2f}s | total={row['pipeline_seconds']:.2f}s | peak RSS≈{peak_rss:.1f}MB", flush=True)

    summary = aggregate(raw_rows)
    summary_csv = output_dir / "metrics" / "runtime_summary.csv"
    write_csv(summary_csv, summary)
    table3_csv = output_dir / "metrics" / "Table3_CPU_Efficiency.csv"
    # Table 3 includes the measured setup and per-method time/memory summary.
    table3_rows = []
    for item in summary:
        table3_rows.append({
            "method": item["method"], "resolution": item["resolution"],
            "runs": item["runs"], "image_count": item["image_count"], "repeats": item["repeats"],
            "preprocess_mean_s": item["preprocess_mean_s"], "preprocess_std_s": item["preprocess_std_s"],
            "colie_mean_s": item["colie_mean_s"], "colie_std_s": item["colie_std_s"],
            "end_to_end_mean_s": item["pipeline_mean_s"], "end_to_end_std_s": item["pipeline_std_s"],
            "peak_rss_mean_mb": item["peak_rss_mean_mb"], "peak_rss_max_mb": item["peak_rss_max_mb"],
            "CPU_threads": args.cpu_threads, "epochs": args.epochs, "down_size": args.down_size,
        })
    write_csv(table3_csv, table3_rows)
    make_fig8(summary, output_dir / "figures")
    print("\n" + "=" * 76)
    print(f"Raw per-run results: {raw_csv}")
    print(f"Summary: {summary_csv}")
    print(f"Table 3: {table3_csv}")
    print(f"Fig. 8: {output_dir / 'figures' / 'Fig8_CPU_Runtime_vs_Resolution.png'}")
    print("Efficiency benchmark completed.")
    print("=" * 76)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="E CPU efficiency benchmark for C0/C1/C3GT")
    parser.add_argument("--high-dir", type=Path, default=DEFAULT_HIGH_DIR, help="默认 E/data/high")
    parser.add_argument("--colie-dir", type=Path, default=DEFAULT_COLIE_DIR, help="默认 modules/a_colie_cpu")
    parser.add_argument("--preprocess-script", type=Path, default=DEFAULT_PREPROCESS, help="默认 modules/c_improved/preprocess.py")
    parser.add_argument("--seeded-runner", type=Path, default=DEFAULT_SEEDED_RUNNER, help="默认 modules/e_robustness/run_colie_seeded.py")
    parser.add_argument("--output-dir", type=Path, default=E_DIR / "results" / "efficiency")
    parser.add_argument("--max-images", type=int, default=3, help="自然排序后选择前 N 张图像，默认 3")
    parser.add_argument("--resolutions", nargs="+", type=parse_resolution, default=[(300, 200), (600, 400), (1200, 800)], help="例如 300x200 600x400 1200x800")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--down-size", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--worker-config", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats <= 0 or args.epochs <= 0 or args.down_size <= 0 or args.cpu_threads <= 0:
        parser.error("repeats、epochs、down-size、cpu-threads 均须为正整数")
    if args.max_images is not None and args.max_images <= 0:
        parser.error("max-images 必须为正整数")
    if not args.resolutions:
        parser.error("至少指定一个分辨率")
    return args


def main() -> int:
    args = parse_args()
    if args.worker_config:
        return worker(args.worker_config.resolve())
    return master(args)


if __name__ == "__main__":
    raise SystemExit(main())
