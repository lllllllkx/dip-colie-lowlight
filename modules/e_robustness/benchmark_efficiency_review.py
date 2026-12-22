#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Balanced re-check of E CPU efficiency timings for C0/C1/C3GT.

Uses the existing benchmark_efficiency.py --worker-config as a one-job worker,
but changes the master protocol:
  * blocked randomized order: C0/C1/C3GT for each same image/resolution/repeat
    are run close together, with method order randomized;
  * optional short warm-up (excluded from results);
  * records system CPU load, worker-tree CPU load, and CPU frequency while each
    worker is running;
  * reports mean/SD and robust median/MAD/CV statistics;
  * saves to a new output directory by default; never overwrites old results.

Run from E/code in the project's .venv:
  python benchmark_efficiency_review.py --output-dir ../results/efficiency_review_v2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import psutil

import benchmark_efficiency as base

SCRIPT_DIR = Path(__file__).resolve().parent
E_DIR = Path(__file__).resolve().parents[2]
BASE_WORKER = SCRIPT_DIR / "benchmark_efficiency.py"
DEFAULT_OUTPUT = E_DIR / "results" / "efficiency_review_v2"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def safe_cpu_freq_mhz() -> float | None:
    try:
        freq = psutil.cpu_freq()
        if freq and freq.current and freq.current > 0:
            return float(freq.current)
    except Exception:
        pass
    return None


class ProcessTreeSampler:
    """Sample RSS and CPU for a process tree without resetting CPU baselines.

    Important: psutil.Process.cpu_percent(interval=None) keeps its previous
    CPU-times baseline on the Process object. Recreating Process objects at
    every sample resets that baseline, causing repeated zero readings. This
    sampler caches Process objects by PID + creation time and primes each new
    process exactly once before using its subsequent samples.

    The returned process-tree CPU percentage is the sum of per-process CPU
    percentages. Like psutil's process CPU percentage, it can exceed 100% when
    multiple CPU cores are used concurrently.
    """

    def __init__(self, root_pid: int):
        self.root_pid = int(root_pid)
        self._processes: dict[int, tuple[float, psutil.Process]] = {}
        self.valid_cpu_samples = 0
        self.sample_count = 0
        self.max_process_count = 0
        self.last_active_pids: tuple[int, ...] = ()

    def _cached_process(self, candidate: psutil.Process) -> tuple[psutil.Process, bool] | None:
        try:
            pid = candidate.pid
            created = candidate.create_time()
        except psutil.Error:
            return None

        cached = self._processes.get(pid)
        if cached is not None and abs(cached[0] - created) < 1e-6:
            return cached[1], False

        # New process or PID reuse: cache this Process object and prime its
        # cpu_percent counter. Its first reading is intentionally not included.
        self._processes[pid] = (created, candidate)
        try:
            candidate.cpu_percent(interval=None)
        except psutil.Error:
            return None
        return candidate, True

    def sample(self) -> tuple[float, float | None]:
        try:
            root = psutil.Process(self.root_pid)
            candidates = [root] + root.children(recursive=True)
        except psutil.Error:
            candidates = []

        rss_bytes = 0
        cpu_total = 0.0
        cpu_processes = 0
        active_pids: list[int] = []
        for candidate in candidates:
            cached_result = self._cached_process(candidate)
            if cached_result is None:
                continue
            process, is_new = cached_result
            active_pids.append(process.pid)
            try:
                rss_bytes += process.memory_info().rss
            except psutil.Error:
                pass
            if not is_new:
                try:
                    cpu_total += float(process.cpu_percent(interval=None))
                    cpu_processes += 1
                except psutil.Error:
                    pass

        self.sample_count += 1
        self.max_process_count = max(self.max_process_count, len(active_pids))
        self.last_active_pids = tuple(sorted(active_pids))
        if cpu_processes:
            self.valid_cpu_samples += 1
            cpu_value: float | None = cpu_total
        else:
            cpu_value = None
        return rss_bytes / (1024.0 * 1024.0), cpu_value


def run_one_job(config: dict[str, Any], worker_log: Path, sample_interval: float) -> dict[str, Any]:
    config_path = Path(config["work_dir"]) / "worker_config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = str(config["cpu_threads"])
    env["MKL_NUM_THREADS"] = str(config["cpu_threads"])
    env["OPENBLAS_NUM_THREADS"] = str(config["cpu_threads"])
    env["NUMEXPR_NUM_THREADS"] = str(config["cpu_threads"])

    command = [sys.executable, str(BASE_WORKER), "--worker-config", str(config_path)]
    worker_log.parent.mkdir(parents=True, exist_ok=True)

    # Prime system CPU sampling before starting the worker.
    try:
        psutil.cpu_percent(interval=None)
    except Exception:
        pass

    rss_peak = 0.0
    process_cpu_samples: list[float] = []
    system_cpu_samples: list[float] = []
    cpu_freq_samples: list[float] = []
    sampler: ProcessTreeSampler | None = None
    started = time.perf_counter()
    with worker_log.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            command, cwd=str(SCRIPT_DIR), env=env,
            stdout=log_file, stderr=subprocess.STDOUT,
        )
        sampler = ProcessTreeSampler(proc.pid)
        # Prime system-wide CPU counters before collecting interval samples.
        try:
            psutil.cpu_percent(interval=None)
        except Exception:
            pass

        # Call sample() immediately to prime every process currently in the
        # tree. Then reuse the cached Process objects on every later sample.
        rss, _ = sampler.sample()
        rss_peak = max(rss_peak, rss)
        while True:
            time.sleep(sample_interval)
            rss, proc_cpu = sampler.sample()
            rss_peak = max(rss_peak, rss)
            if proc_cpu is not None:
                process_cpu_samples.append(proc_cpu)
            try:
                system_cpu_samples.append(float(psutil.cpu_percent(interval=None)))
            except Exception:
                pass
            freq = safe_cpu_freq_mhz()
            if freq is not None:
                cpu_freq_samples.append(freq)
            if proc.poll() is not None:
                break
        return_code = proc.returncode
    worker_elapsed = time.perf_counter() - started

    if return_code != 0:
        detail = worker_log.read_text(encoding="utf-8", errors="replace")[-7000:]
        raise RuntimeError(f"工作进程失败：{config['job_name']}\n{detail}")
    if not process_cpu_samples or max(process_cpu_samples) <= 0.0:
        raise RuntimeError(
            f"进程树 CPU 监控没有得到有效的非零采样：{config['job_name']}。"
            f"请检查 records 日志、采样间隔和进程状态后再继续。"
        )

    result_path = Path(config["work_dir"]) / "worker_result.json"
    if not result_path.is_file():
        raise FileNotFoundError(f"未生成 worker_result.json：{result_path}")
    result = json.loads(result_path.read_text(encoding="utf-8"))

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    return {
        **result,
        "job_name": config["job_name"],
        "run_order": config["run_order"],
        "block_id": config["block_id"],
        "is_warmup": config["is_warmup"],
        "warmup_epochs": config.get("warmup_epochs", 0),
        "peak_rss_mb": rss_peak,
        "worker_elapsed_seconds": worker_elapsed,
        "external_overhead_seconds": worker_elapsed - float(result["pipeline_seconds"]),
        "system_cpu_percent_mean": mean(system_cpu_samples),
        "system_cpu_percent_max": max(system_cpu_samples) if system_cpu_samples else None,
        "process_tree_cpu_percent_mean": mean(process_cpu_samples),
        "process_tree_cpu_percent_max": max(process_cpu_samples) if process_cpu_samples else None,
        "process_tree_cpu_valid_samples": len(process_cpu_samples),
        "process_tree_sample_count": sampler.sample_count if sampler else 0,
        "process_tree_max_process_count": sampler.max_process_count if sampler else 0,
        "cpu_frequency_mhz_mean": mean(cpu_freq_samples),
        "cpu_frequency_mhz_min": min(cpu_freq_samples) if cpu_freq_samples else None,
        "cpu_frequency_mhz_max": max(cpu_freq_samples) if cpu_freq_samples else None,
    }


def stats(values: list[float]) -> dict[str, float]:
    import numpy as np
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=0))
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    cv = float(std / mean * 100.0) if mean else 0.0
    return {
        "mean": mean, "std_population": std, "median": median,
        "MAD": mad, "CV_percent": cv, "min": float(arr.min()), "max": float(arr.max()),
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not row.get("is_warmup", False):
            groups[(row["method"], int(row["width"]), int(row["height"]))].append(row)
    summary: list[dict[str, Any]] = []
    for (method, width, height), group in sorted(groups.items(), key=lambda kv: (kv[0][1] * kv[0][2], kv[0][0])):
        out: dict[str, Any] = {
            "method": method, "width": width, "height": height,
            "resolution": f"{width}x{height}", "pixel_count": width * height,
            "runs": len(group), "image_count": len({r['sample_id'] for r in group}),
            "repeats": len({int(r['repeat']) for r in group}),
        }
        for source_key, prefix in (
            ("preprocess_seconds", "preprocess"),
            ("colie_seconds", "colie"),
            ("pipeline_seconds", "end_to_end"),
            ("worker_elapsed_seconds", "worker_elapsed"),
            ("peak_rss_mb", "peak_rss"),
            ("system_cpu_percent_mean", "system_cpu_percent"),
            ("process_tree_cpu_percent_mean", "process_tree_cpu_percent"),
            ("process_tree_cpu_valid_samples", "process_tree_cpu_valid_samples"),
            ("process_tree_sample_count", "process_tree_sample_count"),
            ("process_tree_max_process_count", "process_tree_max_process_count"),
            ("cpu_frequency_mhz_mean", "cpu_frequency_mhz"),
        ):
            vals = [float(r[source_key]) for r in group if r.get(source_key) is not None]
            if vals:
                st = stats(vals)
                for k, v in st.items():
                    out[f"{prefix}_{k}"] = v
        summary.append(out)
    return summary


def make_paired_deltas(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Compare methods within same image/resolution/repeat block."""
    lookup = {}
    for r in rows:
        if not r.get("is_warmup", False):
            key = (r["sample_id"], int(r["width"]), int(r["height"]), int(r["repeat"]))
            lookup[(key, r["method"])] = r
    output = []
    keys = sorted({k[0] for k in lookup})
    for key in keys:
        c0 = lookup.get((key, "C0_CoLIE"))
        if not c0:
            continue
        for method in ("C1_Fixed", "C3GT_Proposed"):
            other = lookup.get((key, method))
            if not other:
                continue
            output.append({
                "sample_id": key[0], "width": key[1], "height": key[2], "repeat": key[3],
                "comparison": f"{method} minus C0_CoLIE",
                "C0_end_to_end_s": c0["pipeline_seconds"],
                "method_end_to_end_s": other["pipeline_seconds"],
                "delta_seconds": float(other["pipeline_seconds"]) - float(c0["pipeline_seconds"]),
                "C0_system_cpu_percent": c0.get("system_cpu_percent_mean"),
                "method_system_cpu_percent": other.get("system_cpu_percent_mean"),
            })
    write_csv(output_path, output)


def make_fig8(summary: list[dict[str, Any]], output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    order = ["C0_CoLIE", "C1_Fixed", "C3GT_Proposed"]
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for method in order:
        group = sorted([x for x in summary if x["method"] == method], key=lambda r: r["pixel_count"])
        if not group:
            continue
        x = [x["resolution"] for x in group]
        y = [x["end_to_end_mean"] for x in group]
        err = [x["end_to_end_std_population"] for x in group]
        ax.errorbar(x, y, yerr=err, marker="o", capsize=4, linewidth=2, label=method)
    ax.set_xlabel("Input image resolution")
    ax.set_ylabel("Mean end-to-end processing time per image (s)")
    ax.set_title("CPU Runtime vs. Input Resolution (Balanced Re-check)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "Fig8_CPU_Runtime_vs_Resolution_review.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.8))
    for method in order:
        group = sorted([x for x in summary if x["method"] == method], key=lambda r: r["pixel_count"])
        if not group:
            continue
        x = [x["resolution"] for x in group]
        y = [x.get("end_to_end_CV_percent", 0.0) for x in group]
        ax.plot(x, y, marker="o", linewidth=2, label=method)
    ax.set_xlabel("Input image resolution")
    ax.set_ylabel("Runtime coefficient of variation (%)")
    ax.set_title("Runtime Variability Check")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "Fig8b_Runtime_CV_review.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def environment_info(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np
    import torch
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "os": platform.platform(), "processor": platform.processor() or platform.machine(),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 3),
        "python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_threads": args.cpu_threads, "epochs": args.epochs,
        "down_size": args.down_size, "repeats": args.repeats,
        "repeat_offset": args.repeat_offset,
        "order_seed": args.order_seed, "warmup_epochs": args.warmup_epochs,
        "sampling_interval_seconds": args.sample_interval,
        "timing_definition": "preprocess_seconds + colie_seconds; colie_seconds includes seeded-runner startup, PyTorch import, CoLIE image load, optimization, upsampling/filtering, and output save",
        "order_policy": "randomized blocks; methods for same sample/resolution/repeat are run close together in randomized order",
        "cpu_monitoring": "system CPU utilization and CPU frequency sampled during each job; worker-tree CPU utilization uses cached psutil.Process instances keyed by PID/create_time, with one discarded priming sample per process",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Balanced re-check of E CPU efficiency timing")
    parser.add_argument("--high-dir", type=Path, default=E_DIR / "data" / "high")
    parser.add_argument("--colie-dir", type=Path, default=E_DIR / "modules" / "a_colie_cpu")
    parser.add_argument("--preprocess-script", type=Path, default=E_DIR / "modules" / "c_improved" / "preprocess.py")
    parser.add_argument("--seeded-runner", type=Path, default=SCRIPT_DIR / "run_colie_seeded.py")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-images", type=int, default=3)
    parser.add_argument("--resolutions", nargs="+", type=base.parse_resolution, default=[(300, 200), (600, 400), (1200, 800)])
    parser.add_argument("--methods", nargs="+", choices=base.METHODS, default=list(base.METHODS))
    parser.add_argument("--repeats", type=int, default=2, help="本次新增的重复次数")
    parser.add_argument("--repeat-offset", type=int, default=0, help="重复编号偏移；如已有 rep1/2，新增三次可设为 2，编号为 rep3/4/5")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup-epochs", type=int, default=10, help="每种方法在 600x400 运行一次预热；0 表示关闭；预热不计入统计")
    parser.add_argument("--down-size", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--order-seed", type=int, default=20261217)
    parser.add_argument("--sample-interval", type=float, default=0.2)
    args = parser.parse_args()

    if args.repeats <= 0 or args.repeat_offset < 0 or args.epochs <= 0 or args.cpu_threads <= 0 or args.down_size <= 0:
        parser.error("repeats 必须为正整数；repeat-offset 必须非负；epochs、cpu-threads、down-size 必须为正整数")
    if args.warmup_epochs < 0 or args.sample_interval <= 0:
        parser.error("warmup-epochs 必须非负，sample-interval 必须大于 0")
    if len(set(args.methods)) != len(args.methods):
        parser.error("methods 中不能重复")

    high_dir = args.high_dir.resolve()
    colie_dir = args.colie_dir.resolve()
    preprocess_script = args.preprocess_script.resolve()
    seeded_runner = args.seeded_runner.resolve()
    output_dir = args.output_dir.resolve()
    for label, p in (("E/data/high", high_dir), ("CoLIE CPU module", colie_dir), ("C3GT preprocess", preprocess_script), ("run_colie_seeded.py", seeded_runner), ("benchmark_efficiency.py worker", BASE_WORKER)):
        if not p.exists():
            raise SystemExit(f"缺少{label}：{p}")
    if not (colie_dir / "colie.py").is_file():
        raise SystemExit(f"缺少 {colie_dir / 'colie.py'}")
    if output_dir.exists():
        raise SystemExit(f"输出目录已存在，为保护旧数据请换一个目录：{output_dir}")
    output_dir.mkdir(parents=True)

    # Environment preflight, including the NumPy/PyTorch bridge.
    try:
        import numpy as np
        import torch
        torch.from_numpy(np.zeros(1, dtype=np.float32))
        if torch.cuda.is_available():
            raise RuntimeError("检测到 CUDA；本实验要求 CPU-only")
    except Exception as exc:
        raise SystemExit(f"CPU 环境预检失败，尚未开始计时：{exc}") from exc

    from PIL import Image, ImageOps
    image_files = sorted(
        [p for p in high_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}],
        key=base.natural_key,
    )
    if args.max_images is not None:
        image_files = image_files[:args.max_images]
    if not image_files:
        raise SystemExit(f"{high_dir} 中没有可用图像")

    # Prepare identical darkened inputs outside the timed section.
    prepared_map: dict[tuple[int, int, str], Path] = {}
    input_root = output_dir / "benchmark_inputs"
    for width, height in args.resolutions:
        for source in image_files:
            with Image.open(source) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                resized = rgb.resize((width, height), Image.Resampling.LANCZOS)
                arr = np.asarray(resized, dtype=np.float32) / 255.0
            dark = np.clip(np.power(arr, args.gamma), 0.0, 1.0)
            dark_u8 = np.floor(dark * 255.0 + 0.5).astype(np.uint8)
            prepared = input_root / f"{width}x{height}" / f"{source.stem}.png"
            base.save_rgb(dark_u8, prepared)
            prepared_map[(width, height, source.stem)] = prepared

    env_info = environment_info(args)
    (output_dir / "records").mkdir(parents=True)
    (output_dir / "records" / "efficiency_review_environment.json").write_text(json.dumps(env_info, ensure_ascii=False, indent=2), encoding="utf-8")

    # Each warm-up is separate and excluded. Use the first image at 600x400 where possible.
    rows_all: list[dict[str, Any]] = []
    run_order = 0
    if args.warmup_epochs > 0:
        warm_resolution = (600, 400) if (600, 400) in args.resolutions else args.resolutions[0]
        warm_source = image_files[0]
        for method in args.methods:
            run_order += 1
            job_name = f"WARMUP_{method}_{warm_resolution[0]}x{warm_resolution[1]}"
            work_dir = output_dir / "warmup" / job_name
            cfg = {
                "method": method, "sample_id": warm_source.stem,
                "source_filename": warm_source.name,
                "prepared_input": str(prepared_map[(warm_resolution[0], warm_resolution[1], warm_source.stem)]),
                "width": warm_resolution[0], "height": warm_resolution[1], "repeat": 0,
                "colie_dir": str(colie_dir), "preprocess_script": str(preprocess_script),
                "seeded_runner": str(seeded_runner), "work_dir": str(work_dir),
                "epochs": args.warmup_epochs, "down_size": args.down_size,
                "cpu_threads": args.cpu_threads, "seed": args.seed,
                "job_name": job_name, "run_order": run_order, "block_id": "warmup", "is_warmup": True,
            }
            print(f"[WARMUP {method}] {args.warmup_epochs} epochs (excluded from statistics)", flush=True)
            result = run_one_job(cfg, work_dir / "worker.log", args.sample_interval)
            rows_all.append(result)

    # Build balanced blocks: same source/resolution/repeat, randomized method order.
    blocks: list[tuple[int, int, Path, int]] = []
    for width, height in args.resolutions:
        for source in image_files:
            for repeat_index in range(1, args.repeats + 1):
                repeat = args.repeat_offset + repeat_index
                blocks.append((width, height, source, repeat))
    rng = random.Random(args.order_seed)
    rng.shuffle(blocks)

    expected = len(blocks) * len(args.methods)
    completed = 0
    for block_number, (width, height, source, repeat) in enumerate(blocks, start=1):
        methods = list(args.methods)
        rng.shuffle(methods)
        block_id = f"{width}x{height}__{source.stem}__rep{repeat}"
        for method in methods:
            completed += 1
            run_order += 1
            prepared = prepared_map[(width, height, source.stem)]
            job_name = f"{method}__{width}x{height}__{source.stem}__rep{repeat}"
            work_dir = output_dir / "work" / job_name
            cfg = {
                "method": method, "sample_id": source.stem,
                "source_filename": source.name, "prepared_input": str(prepared),
                "width": width, "height": height, "repeat": repeat,
                "colie_dir": str(colie_dir), "preprocess_script": str(preprocess_script),
                "seeded_runner": str(seeded_runner), "work_dir": str(work_dir),
                "epochs": args.epochs, "down_size": args.down_size,
                "cpu_threads": args.cpu_threads, "seed": args.seed,
                "job_name": job_name, "run_order": run_order, "block_id": block_id, "is_warmup": False,
            }
            print(f"[{completed}/{expected}] block {block_number}/{len(blocks)} | {method} | {width}x{height} | {source.name} | rep {repeat}", flush=True)
            result = run_one_job(cfg, work_dir / "worker.log", args.sample_interval)
            result.update({
                "epochs": args.epochs, "down_size": args.down_size,
                "cpu_threads": args.cpu_threads, "gamma_darkening": args.gamma,
                "order_seed": args.order_seed,
            })
            rows_all.append(result)
            formal_rows = [r for r in rows_all if not r.get("is_warmup", False)]
            write_csv(output_dir / "metrics" / "runtime_per_image_review.csv", formal_rows)
            print(
                f"    prep={result['preprocess_seconds']:.2f}s | CoLIE={result['colie_seconds']:.2f}s | "
                f"total={result['pipeline_seconds']:.2f}s | peak RSS={result['peak_rss_mb']:.1f}MB | "
                f"system CPU avg={result.get('system_cpu_percent_mean')}% | "
                f"process-tree CPU avg={result.get('process_tree_cpu_percent_mean')}% "
                f"(valid samples={result.get('process_tree_cpu_valid_samples')}) | "
                f"CPU MHz avg={result.get('cpu_frequency_mhz_mean')}", flush=True,
            )

    formal_rows = [r for r in rows_all if not r.get("is_warmup", False)]
    summary = summarize(formal_rows)
    write_csv(output_dir / "metrics" / "runtime_summary_review.csv", summary)
    table_rows = []
    for s in summary:
        table_rows.append({
            "method": s["method"], "resolution": s["resolution"], "runs": s["runs"],
            "preprocess_mean_s": s.get("preprocess_mean"), "preprocess_std_s": s.get("preprocess_std_population"),
            "colie_mean_s": s.get("colie_mean"), "colie_std_s": s.get("colie_std_population"),
            "end_to_end_mean_s": s.get("end_to_end_mean"), "end_to_end_std_s": s.get("end_to_end_std_population"),
            "end_to_end_median_s": s.get("end_to_end_median"), "end_to_end_MAD_s": s.get("end_to_end_MAD"),
            "end_to_end_CV_percent": s.get("end_to_end_CV_percent"),
            "peak_rss_mean_mb": s.get("peak_rss_mean"), "peak_rss_max_mb": s.get("peak_rss_max"),
            "system_cpu_percent_mean": s.get("system_cpu_percent_mean"),
            "process_tree_cpu_percent_mean": s.get("process_tree_cpu_percent_mean"),
            "process_tree_cpu_percent_std": s.get("process_tree_cpu_percent_std_population"),
            "process_tree_cpu_valid_samples_mean": s.get("process_tree_cpu_valid_samples_mean"),
            "cpu_frequency_mhz_mean": s.get("cpu_frequency_mhz_mean"),
            "cpu_threads": args.cpu_threads, "epochs": args.epochs, "down_size": args.down_size,
        })
    write_csv(output_dir / "metrics" / "Table3_CPU_Efficiency_review.csv", table_rows)
    make_paired_deltas(formal_rows, output_dir / "metrics" / "paired_runtime_deltas.csv")
    make_fig8(summary, output_dir / "figures")
    write_csv(output_dir / "records" / "runtime_run_order.csv", [
        {k: r.get(k) for k in ("run_order", "block_id", "method", "sample_id", "width", "height", "repeat", "is_warmup")}
        for r in rows_all
    ])

    protocol = {
        **env_info,
        "high_dir": str(high_dir), "colie_dir": str(colie_dir),
        "preprocess_script": str(preprocess_script), "seeded_runner": str(seeded_runner),
        "images": [p.name for p in image_files],
        "resolutions": [f"{w}x{h}" for w, h in args.resolutions],
        "methods": list(args.methods), "formal_jobs": expected,
        "repeat_numbers": [args.repeat_offset + i for i in range(1, args.repeats + 1)],
        "warmup_jobs": len(args.methods) if args.warmup_epochs > 0 else 0,
        "input_preparation": "RGB resize + Gamma darkening prepared once outside timed runs and reused across methods",
        "note": "The benchmark intentionally interleaves methods within each same-image/resolution/repeat block to reduce time-order confounding.",
    }
    (output_dir / "records" / "efficiency_review_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n效率复核完成")
    print(f"逐次记录：{output_dir / 'metrics' / 'runtime_per_image_review.csv'}")
    print(f"统计表：{output_dir / 'metrics' / 'runtime_summary_review.csv'}")
    print(f"Table 3：{output_dir / 'metrics' / 'Table3_CPU_Efficiency_review.csv'}")
    print(f"配对时间差：{output_dir / 'metrics' / 'paired_runtime_deltas.csv'}")
    print(f"Fig.8：{output_dir / 'figures' / 'Fig8_CPU_Runtime_vs_Resolution_review.png'}")
    print(f"变异系数图：{output_dir / 'figures' / 'Fig8b_Runtime_CV_review.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
