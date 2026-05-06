"""特征分析与可视化 (EDA)。

读取清洗后的样本，输出以下图表到 output/eda/：
- 01_basic_distributions.png : n_points / duration / path_km / straight_km 直方图
- 02_speed_distributions.png : 平均/最大速度直方图
- 03_call_type.png           : CALL_TYPE 占比
- 04_hour_weekday.png        : 出发小时与星期组合热力图 + 边缘分布
- 05_pickup_dropoff_heat.png : 上下车点空间热力图（hexbin）
- 06_path_vs_duration.png    : 路径长度 vs 时长 的散点 (含密度)
- 07_straight_ratio.png      : 直线比 / 曲率分布

并输出文本摘要 eda_summary.txt 方便写报告时引用数字。
"""

from __future__ import annotations

import os
import sys
from io import StringIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (
    EDA_DIR,
    PORTO_BBOX,
    ensure_dirs,
    load_cleaned,
    setup_matplotlib,
    timer,
)

setup_matplotlib()


def figpath(name: str) -> str:
    return os.path.join(EDA_DIR, name)


def basic_distributions(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    cols = [
        ("n_points", "Number of GPS points"),
        ("duration_sec", "Trip duration (sec)"),
        ("path_km", "Path length (km)"),
        ("straight_km", "Straight-line distance (km)"),
    ]
    for ax, (col, title) in zip(axes.flat, cols):
        data = df[col].dropna()
        # 取 99 分位以下，避免极端长尾压扁主体
        upper = float(np.quantile(data, 0.99))
        ax.hist(np.clip(data, None, upper), bins=60, color="#4C78A8", alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel(col)
        ax.set_ylabel("count")
    fig.suptitle("Basic feature distributions (clipped at p99)")
    fig.tight_layout()
    fig.savefig(figpath("01_basic_distributions.png"))
    plt.close(fig)


def speed_distributions(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, col, title, color in [
        (axes[0], "mean_speed_kmh", "Mean speed (km/h)", "#54A24B"),
        (axes[1], "max_speed_kmh", "Max segment speed (km/h)", "#E45756"),
    ]:
        data = df[col].dropna()
        upper = float(np.quantile(data, 0.99))
        ax.hist(np.clip(data, None, upper), bins=60, color=color, alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel(col)
    fig.tight_layout()
    fig.savefig(figpath("02_speed_distributions.png"))
    plt.close(fig)


def call_type(df: pd.DataFrame) -> None:
    if "CALL_TYPE" not in df.columns:
        return
    vc = df["CALL_TYPE"].astype(str).value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(vc.index.astype(str), vc.values, color=["#4C78A8", "#F58518", "#54A24B", "#B279A2"])
    ax.set_title("CALL_TYPE distribution")
    ax.set_xlabel("CALL_TYPE")
    ax.set_ylabel("count")
    for i, v in enumerate(vc.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(figpath("03_call_type.png"))
    plt.close(fig)


def hour_weekday(df: pd.DataFrame) -> None:
    if "hour" not in df.columns or "weekday" not in df.columns:
        return
    pivot = (
        df.dropna(subset=["hour", "weekday"])
        .groupby(["weekday", "hour"]).size().unstack(fill_value=0)
    )
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [3, 1]})
    sns.heatmap(pivot, ax=axes[0], cmap="rocket_r", cbar_kws={"label": "trips"})
    axes[0].set_title("Trips heatmap by weekday (0=Mon) and hour")
    axes[0].set_xlabel("hour of day")
    axes[0].set_ylabel("weekday")

    by_hour = df["hour"].value_counts().sort_index()
    axes[1].bar(by_hour.index, by_hour.values, color="#4C78A8")
    axes[1].set_title("Trips by hour")
    axes[1].set_xlabel("hour")
    axes[1].set_ylabel("count")
    fig.tight_layout()
    fig.savefig(figpath("04_hour_weekday.png"))
    plt.close(fig)


def pickup_dropoff_heat(df: pd.DataFrame) -> None:
    bbox = PORTO_BBOX
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, lon_col, lat_col, title, cmap in [
        (axes[0], "start_lon", "start_lat", "Pickup density", "Blues"),
        (axes[1], "end_lon", "end_lat", "Dropoff density", "Reds"),
    ]:
        ax.hexbin(
            df[lon_col], df[lat_col],
            gridsize=80, cmap=cmap, mincnt=1, bins="log",
            extent=(bbox["lon_min"], bbox["lon_max"], bbox["lat_min"], bbox["lat_max"]),
        )
        ax.set_title(title)
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(figpath("05_pickup_dropoff_heat.png"))
    plt.close(fig)


def path_vs_duration(df: pd.DataFrame) -> None:
    n = min(40_000, len(df))
    sub = df.sample(n=n, random_state=0)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(
        sub["duration_sec"] / 60.0,
        sub["path_km"],
        s=4, alpha=0.25, color="#4C78A8",
    )
    ax.set_xlabel("duration (min)")
    ax.set_ylabel("path length (km)")
    ax.set_title(f"Path length vs duration (n={n:,})")
    ax.set_xlim(0, np.quantile(sub["duration_sec"], 0.99) / 60.0)
    ax.set_ylim(0, np.quantile(sub["path_km"], 0.99))
    fig.tight_layout()
    fig.savefig(figpath("06_path_vs_duration.png"))
    plt.close(fig)


def straight_curv(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sub = df["straight_ratio"].dropna()
    axes[0].hist(np.clip(sub, 0, 1), bins=50, color="#72B7B2", alpha=0.85)
    axes[0].set_title("Straight ratio (straight_km / path_km)")
    axes[0].set_xlabel("ratio")

    sub2 = df["curvature"].dropna()
    upper = float(np.quantile(sub2, 0.99))
    axes[1].hist(np.clip(sub2, None, upper), bins=50, color="#B279A2", alpha=0.85)
    axes[1].set_title("Total curvature (sum of turning angles)")
    axes[1].set_xlabel("radians")
    fig.tight_layout()
    fig.savefig(figpath("07_straight_ratio.png"))
    plt.close(fig)


def write_summary(df: pd.DataFrame) -> None:
    buf = StringIO()
    w = lambda s="": buf.write(str(s) + "\n")
    w("=" * 70)
    w("EDA 摘要 (用于报告引用)")
    w("=" * 70)
    w(f"样本规模: {len(df):,}")
    w()
    cols = [
        "n_points", "duration_sec", "path_km", "straight_km",
        "max_speed_kmh", "mean_speed_kmh", "straight_ratio", "curvature",
    ]
    desc = df[cols].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    w("数值特征统计:")
    w(desc.to_string(float_format=lambda x: f"{x:,.3f}"))
    w()
    if "CALL_TYPE" in df.columns:
        w("CALL_TYPE 占比:")
        vc = df["CALL_TYPE"].astype(str).value_counts(normalize=True)
        for k, v in vc.items():
            w(f"  {k:<5} {v * 100:6.2f}%")
        w()
    if "hour" in df.columns:
        peak = df["hour"].value_counts().sort_values(ascending=False).head(3)
        w(f"出行高峰小时 Top3: {list(peak.index)}")
    if "weekday" in df.columns:
        peak2 = df["weekday"].value_counts().sort_values(ascending=False).head(3)
        w(f"出行高峰星期 Top3 (0=Mon): {list(peak2.index)}")

    with open(os.path.join(EDA_DIR, "eda_summary.txt"), "w", encoding="utf-8") as f:
        f.write(buf.getvalue())


def main() -> None:
    ensure_dirs(EDA_DIR)
    df = load_cleaned()

    with timer("EDA 出图"):
        basic_distributions(df)
        speed_distributions(df)
        call_type(df)
        hour_weekday(df)
        pickup_dropoff_heat(df)
        path_vs_duration(df)
        straight_curv(df)
        write_summary(df)
    print(f"[OK] EDA 输出已写到: {EDA_DIR}")


if __name__ == "__main__":
    main()
