#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone self-test for the psutil process-tree CPU sampler.

Run from E/code:
    python test_process_tree_monitor.py
This starts a short CPU-bound parent + child workload. It does not need CoLIE
or project images. The expected result is multiple valid, non-zero CPU samples.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import benchmark_efficiency_review as review


def main() -> int:
    child_code = (
        "import time; end=time.time()+2.0; x=1\n"
        "while time.time()<end: x=(x*1664525+1013904223)%4294967296"
    )
    parent_code = (
        "import subprocess,sys,time\n"
        f"p=subprocess.Popen([sys.executable,'-c',{child_code!r}])\n"
        "end=time.time()+2.4; x=1\n"
        "while time.time()<end: x=(x*1103515245+12345)%2147483648\n"
        "p.wait()"
    )

    proc = subprocess.Popen([sys.executable, "-c", parent_code])
    sampler = review.ProcessTreeSampler(proc.pid)
    # Prime the root and any child already present; priming values are discarded.
    sampler.sample()

    cpu_samples: list[float] = []
    peak_rss = 0.0
    while proc.poll() is None:
        time.sleep(0.1)
        rss_mb, cpu_percent = sampler.sample()
        peak_rss = max(peak_rss, rss_mb)
        if cpu_percent is not None:
            cpu_samples.append(cpu_percent)
    proc.wait()

    mean_cpu = sum(cpu_samples) / len(cpu_samples) if cpu_samples else 0.0
    max_cpu = max(cpu_samples) if cpu_samples else 0.0
    print(f"Valid process-tree CPU samples: {len(cpu_samples)}")
    print(f"Sampler calls: {sampler.sample_count}")
    print(f"Maximum processes observed: {sampler.max_process_count}")
    print(f"Mean process-tree CPU: {mean_cpu:.2f}%")
    print(f"Max process-tree CPU: {max_cpu:.2f}%")
    print(f"Peak sampled RSS: {peak_rss:.1f} MB")

    if len(cpu_samples) < 5 or max_cpu <= 5.0:
        raise SystemExit(
            "FAILED: process-tree CPU sampler did not return enough non-zero samples."
        )
    print("PASS: CPU sampler returns non-zero process-tree CPU measurements.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
