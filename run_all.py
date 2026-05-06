"""一键运行全部步骤（共 7 步）。

每个步骤内部都做了「输出文件存在则跳过」的判断, 因此可重入。
步骤 7 (07_micro_viz.py) 依赖前 6 步的输出，单独运行时也可
直接执行：python code/07_micro_viz.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def run_module(filename: str) -> None:
    path = os.path.join(HERE, filename)
    print("\n" + "#" * 80)
    print(f"# Running {filename}")
    print("#" * 80, flush=True)
    spec = importlib.util.spec_from_file_location(filename.replace(".", "_"), path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    t0 = time.time()
    spec.loader.exec_module(module)
    if hasattr(module, "main"):
        module.main()
    print(f"# Finished {filename} in {time.time() - t0:.1f}s")


def main() -> None:
    steps = [
        "01_clean.py",
        "02_eda.py",
        "03_task1_retrieval.py",
        "04_task2_anomaly.py",
        "05_task3_endpoint.py",
        "06_task4_duration.py",
        "07_micro_viz.py",       # 微观可视化（依赖前 6 步输出）
    ]
    for s in steps:
        run_module(s)


if __name__ == "__main__":
    main()
