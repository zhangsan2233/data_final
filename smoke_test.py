"""快速烟雾测试：用 CSV 前 5000 行验证整条管线核心步骤是否能正常运行。

运行方式（任意 Python）：
    python code\\smoke_test.py
完成后会打印每个步骤是否 OK，并把临时输出写到 output/_smoke。
不会污染正式 output/cleaned 等目录。
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (
    DATA_CSV,
    parse_polyline,
    trajectory_features,
    resample_polyline,
    hausdorff_km,
    haversine_km,
)


def main() -> None:
    print("[1/4] 检查 train.csv ...")
    if not os.path.exists(DATA_CSV):
        print(f"    缺少 {DATA_CSV}，跳过")
        return

    print("[2/4] 读取前 5000 行 ...")
    df = pd.read_csv(DATA_CSV, nrows=5000)
    print(f"    cols={list(df.columns)}")
    print(f"    shape={df.shape}")

    print("[3/4] 解析 POLYLINE 与特征 ...")
    polys = df["POLYLINE"].map(parse_polyline)
    npts = polys.map(len)
    print(f"    avg n_points={npts.mean():.1f}, max={npts.max()}")
    sample = polys[npts >= 5].iloc[:3]
    for i, p in enumerate(sample):
        f = trajectory_features(p)
        print(f"    sample{i} feat: {f}")

    print("[4/4] 重采样 + Hausdorff 计算 ...")
    a = resample_polyline(sample.iloc[0], 32)
    b = resample_polyline(sample.iloc[1], 32)
    print(f"    a.shape={a.shape}, b.shape={b.shape}")
    print(f"    hausdorff_km={hausdorff_km(a, b):.3f}")
    print(f"    pointwise mean km = {haversine_km(a[:, 0], a[:, 1], b[:, 0], b[:, 1]).mean():.3f}")

    print("[OK] 烟雾测试通过")


if __name__ == "__main__":
    main()
