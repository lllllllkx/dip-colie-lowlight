#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Launch the original CPU-adapted colie.py with deterministic RNG seeds."""
from __future__ import annotations
import argparse
import os
import random
import runpy
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("remainder", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    argv = list(args.remainder)
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        raise SystemExit("缺少原版 colie.py 路径和参数")
    colie_script = Path(argv[0]).resolve()
    if not colie_script.is_file():
        raise FileNotFoundError(colie_script)

    # CPU-only variables must be set before importing torch.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)

    random.seed(args.seed)
    import numpy as np
    np.random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 仍可访问 CUDA；请确认环境为 CPU-only")

    sys.path.insert(0, str(colie_script.parent))
    sys.argv = [str(colie_script), *argv[1:]]
    runpy.run_path(str(colie_script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
