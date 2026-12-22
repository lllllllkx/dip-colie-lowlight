#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Preflight checks for the fully local E2 project folder."""
from pathlib import Path
import importlib.util
import sys

E_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    print("E2 环境检查")
    print("E 文件夹：", E_ROOT)
    print("Python：", sys.version.split()[0])
    problems = []

    try:
        import numpy as np
        print("NumPy：", np.__version__)
    except Exception as exc:
        problems.append(f"NumPy 导入失败：{exc}")
        np = None

    try:
        import torch
        print("PyTorch：", torch.__version__)
        print("CUDA available：", torch.cuda.is_available())
        if np is not None:
            try:
                tensor = torch.from_numpy(np.zeros(1, dtype=np.float32))
                print("torch.from_numpy：OK", tensor)
            except Exception as exc:
                problems.append(
                    "PyTorch–NumPy 桥接失败。当前 PyTorch 2.3.1 常见修复："
                    "python -m pip install --force-reinstall \"numpy==1.26.4\"。"
                    f"详细错误：{exc}"
                )
        if torch.cuda.is_available():
            problems.append("检测到 CUDA 可用；请确认安装的是 CPU-only PyTorch。")
    except Exception as exc:
        problems.append(f"PyTorch 导入失败：{exc}")

    for module_name in ("cv2", "PIL", "scipy", "skimage", "matplotlib"):
        try:
            spec = importlib.util.find_spec(module_name)
            print(f"{module_name}：", "已安装" if spec else "缺少")
            if spec is None:
                problems.append(f"缺少依赖 {module_name}。可执行 pip install opencv-python pillow scipy scikit-image matplotlib")
        except Exception as exc:
            problems.append(f"检查 {module_name} 失败：{exc}")

    required_paths = [
        E_ROOT / "data" / "high",
        E_ROOT / "data" / "synthetic_noise",
        E_ROOT / "modules" / "a_colie_cpu" / "colie.py",
        E_ROOT / "modules" / "a_colie_cpu" / "utils.py",
        E_ROOT / "modules" / "a_colie_cpu" / "color.py",
        E_ROOT / "modules" / "a_colie_cpu" / "filter.py",
        E_ROOT / "modules" / "a_colie_cpu" / "loss.py",
        E_ROOT / "modules" / "a_colie_cpu" / "siren.py",
        E_ROOT / "modules" / "c_improved" / "preprocess.py",
    ]
    for path in required_paths:
        ok = path.exists()
        print(("OK   " if ok else "MISS ") + str(path.relative_to(E_ROOT)))
        if not ok:
            problems.append(f"缺少文件：{path.relative_to(E_ROOT)}")

    if problems:
        print("\n检查未通过：")
        for item in problems:
            print(" -", item)
        return 1
    print("\n环境、共享图片资源和本地模块检查通过，可以运行 E2。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
