"""数据清洗脚本。

输入：项目根目录下的 train.csv（约 1.94GB，1.7M 条记录）。
输出：
- output/cleaned/cleaned_sample.parquet（或 .pkl 兜底）：清洗+特征化后的抽样数据集
- output/cleaned/cleaning_report.txt：清洗统计报告（人类可读）

关键步骤：
1) 流式分块读取，逐块解析 POLYLINE，过滤 MISSING_DATA、空轨迹、异常坐标；
2) 计算每条轨迹的统计特征（路径长度、直线距离、平均/最大速度、曲率等）；
3) 基于轨迹层级的统计阈值再做一次离群剔除（如时长极长、速度极高、坐标越界）；
4) 全量清洗结果再随机抽样到 SAMPLE_SIZE，落盘 parquet/pkl 与报告。
"""

from __future__ import annotations

import gc
import os
import sys
import time
from io import StringIO

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (
    CLEAN_DIR,
    CLEANED_PARQUET,
    CLEANED_PICKLE,
    CLEANING_REPORT,
    DATA_CSV,
    PORTO_BBOX,
    RANDOM_STATE,
    SAMPLE_SIZE,
    ensure_dirs,
    parse_polyline,
    save_dataframe,
    timer,
    trajectory_features,
)


CHUNK_SIZE = 50_000


def clean_chunk(chunk: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """对单个 chunk 做清洗 + 特征化，返回保留的轨迹 DataFrame。"""
    n0 = len(chunk)
    stats["raw_rows"] += n0

    # MISSING_DATA: True 的轨迹官方标注为缺失
    if "MISSING_DATA" in chunk.columns:
        is_missing = chunk["MISSING_DATA"].astype(str).str.lower().isin(["true", "1", "yes"])
        stats["dropped_missing"] += int(is_missing.sum())
        chunk = chunk[~is_missing]

    # 解析 POLYLINE
    polylines = chunk["POLYLINE"].map(parse_polyline)
    npts = polylines.map(len)

    # 过滤太短轨迹（<5 个点很难表达任何信息）
    keep_len = npts >= 5
    stats["dropped_too_short"] += int((~keep_len).sum())
    chunk = chunk.loc[keep_len].copy()
    polylines = polylines.loc[keep_len]
    if len(chunk) == 0:
        return chunk.assign(POLYLINE_ARR=[]).iloc[0:0]

    # 计算特征
    feats = polylines.map(trajectory_features)
    feat_df = pd.DataFrame(list(feats.values), index=chunk.index)
    chunk = pd.concat([chunk, feat_df], axis=1)
    chunk["POLYLINE_ARR"] = polylines.values

    # 经纬度边界过滤（用起点/终点）
    bbox = PORTO_BBOX
    in_bbox = (
        chunk["start_lon"].between(bbox["lon_min"], bbox["lon_max"]) &
        chunk["start_lat"].between(bbox["lat_min"], bbox["lat_max"]) &
        chunk["end_lon"].between(bbox["lon_min"], bbox["lon_max"]) &
        chunk["end_lat"].between(bbox["lat_min"], bbox["lat_max"])
    )
    stats["dropped_out_of_bbox"] += int((~in_bbox).sum())
    chunk = chunk.loc[in_bbox]
    if len(chunk) == 0:
        return chunk

    # 速度异常过滤：最大单段速度 > 200 km/h 视为 GPS 跳变（保守阈值）
    bad_speed = chunk["max_speed_kmh"] > 200.0
    stats["dropped_speed_outlier"] += int(bad_speed.sum())
    chunk = chunk.loc[~bad_speed]

    # 时长异常：> 4 小时（多数城市出行 < 1 小时，>4h 罕见且常是异常）
    bad_dur = chunk["duration_sec"] > 4 * 3600
    stats["dropped_duration_outlier"] += int(bad_dur.sum())
    chunk = chunk.loc[~bad_dur]

    # 路径距离 0（始终静止）也丢弃
    bad_zero = chunk["path_km"] <= 1e-3
    stats["dropped_zero_path"] += int(bad_zero.sum())
    chunk = chunk.loc[~bad_zero]

    stats["kept_rows"] += len(chunk)
    return chunk


def main() -> None:
    ensure_dirs(CLEAN_DIR)

    if (
        (os.path.exists(CLEANED_PARQUET) or os.path.exists(CLEANED_PICKLE))
        and os.path.exists(CLEANING_REPORT)
    ):
        print("[SKIP] 清洗结果已存在，直接复用。如需重新生成，请删除 output/cleaned 后再运行。")
        return

    if not os.path.exists(DATA_CSV):
        raise FileNotFoundError(f"找不到 {DATA_CSV}")

    stats = {
        "raw_rows": 0,
        "dropped_missing": 0,
        "dropped_too_short": 0,
        "dropped_out_of_bbox": 0,
        "dropped_speed_outlier": 0,
        "dropped_duration_outlier": 0,
        "dropped_zero_path": 0,
        "kept_rows": 0,
        "chunks": 0,
    }

    kept_chunks = []
    # 注意: 实际 CSV 表头是 DAY_TYPE (带下划线), 这里同时保留 DAYTYPE 兼容写法。
    cols_keep = {
        "TRIP_ID", "CALL_TYPE", "ORIGIN_CALL", "ORIGIN_STAND",
        "TAXI_ID", "TIMESTAMP", "DAY_TYPE", "DAYTYPE",
        "MISSING_DATA", "POLYLINE",
    }

    with timer("分块读取并清洗 train.csv"):
        for i, chunk in enumerate(pd.read_csv(
            DATA_CSV,
            chunksize=CHUNK_SIZE,
            dtype={
                "TRIP_ID": "string",
                "CALL_TYPE": "category",
                "TAXI_ID": "int64",
                "TIMESTAMP": "int64",
                "DAY_TYPE": "category",
                "DAYTYPE": "category",
            },
            usecols=lambda c: c in cols_keep,
            low_memory=False,
        )):
            stats["chunks"] += 1
            # 兼容列名: DAY_TYPE -> DAYTYPE
            if "DAY_TYPE" in chunk.columns and "DAYTYPE" not in chunk.columns:
                chunk = chunk.rename(columns={"DAY_TYPE": "DAYTYPE"})
            cleaned = clean_chunk(chunk, stats)
            if len(cleaned) > 0:
                drop_cols = [c for c in cleaned.columns if c == "POLYLINE"]
                cleaned = cleaned.drop(columns=drop_cols)
                kept_chunks.append(cleaned)
            if i % 5 == 0:
                print(
                    f"  chunk {i}: 累计 raw={stats['raw_rows']}, kept={stats['kept_rows']}",
                    flush=True,
                )

    df = pd.concat(kept_chunks, ignore_index=True)
    del kept_chunks
    gc.collect()

    # 添加时间特征
    ts = pd.to_datetime(df["TIMESTAMP"], unit="s", errors="coerce")
    df["start_time"] = ts
    df["hour"] = ts.dt.hour.astype("Int8")
    df["weekday"] = ts.dt.weekday.astype("Int8")
    df["month"] = ts.dt.month.astype("Int8")
    df["is_weekend"] = (df["weekday"] >= 5).astype("Int8")

    # 全量统计（落报告前先记下）
    total_clean = len(df)

    # 抽样以控制下游计算量
    if total_clean > SAMPLE_SIZE:
        df_sample = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)
    else:
        df_sample = df.reset_index(drop=True)

    # 把 numpy 轨迹数组转成 list 存（parquet 友好）
    df_sample["POLYLINE_ARR"] = df_sample["POLYLINE_ARR"].map(
        lambda a: a.astype(np.float32).tolist() if isinstance(a, np.ndarray) else a
    )

    saved_path = save_dataframe(df_sample, CLEANED_PARQUET, CLEANED_PICKLE)
    print(f"[OK] 已保存清洗样本: {saved_path}  shape={df_sample.shape}")

    # 写人类可读的清洗报告
    write_report(df, df_sample, stats, total_clean)


def write_report(df_full: pd.DataFrame, df_sample: pd.DataFrame, stats: dict, total_clean: int) -> None:
    buf = StringIO()
    w = lambda s="": buf.write(str(s) + "\n")

    w("=" * 70)
    w("Porto Taxi Trajectory 数据清洗报告")
    w("=" * 70)
    w(f"原始 CSV: {DATA_CSV}")
    w(f"扫描分块数: {stats['chunks']}  (chunk_size={CHUNK_SIZE})")
    w()
    w("[1] 行级统计")
    w("-" * 70)
    w(f"原始行数 (raw_rows)               : {stats['raw_rows']:,}")
    w(f"丢弃 - MISSING_DATA=True          : {stats['dropped_missing']:,}")
    w(f"丢弃 - 轨迹点 < 5                 : {stats['dropped_too_short']:,}")
    w(f"丢弃 - 起/终点出 Porto bbox        : {stats['dropped_out_of_bbox']:,}")
    w(f"丢弃 - 单段速度 > 200 km/h         : {stats['dropped_speed_outlier']:,}")
    w(f"丢弃 - 行程时长 > 4h              : {stats['dropped_duration_outlier']:,}")
    w(f"丢弃 - 路径长度 ≈ 0               : {stats['dropped_zero_path']:,}")
    w(f"清洗后保留行数 (kept_rows)        : {stats['kept_rows']:,}")
    w(f"加完时间特征后的最终全量行数      : {total_clean:,}")
    w(f"下游使用抽样规模                  : {len(df_sample):,}  (random_state={RANDOM_STATE})")
    w()

    w("[2] 关键字段缺失统计 (清洗后全量)")
    w("-" * 70)
    miss = df_full[
        [c for c in [
            "CALL_TYPE", "ORIGIN_CALL", "ORIGIN_STAND",
            "TAXI_ID", "DAYTYPE", "start_time",
        ] if c in df_full.columns]
    ].isna().mean()
    for k, v in miss.items():
        w(f"  {k:<14}: missing={v * 100:.3f}%")
    w()

    w("[3] 数值特征分布 (清洗后全量)")
    w("-" * 70)
    desc_cols = [
        "n_points", "duration_sec", "path_km", "straight_km",
        "max_speed_kmh", "mean_speed_kmh", "straight_ratio", "curvature",
    ]
    desc_cols = [c for c in desc_cols if c in df_full.columns]
    desc = df_full[desc_cols].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    desc = desc[[c for c in ["count", "mean", "std", "min", "1%", "25%", "50%", "75%", "95%", "99%", "max"] if c in desc.columns]]
    w(desc.to_string(float_format=lambda x: f"{x:,.4f}"))
    w()

    w("[4] 类别字段分布 (Top10)")
    w("-" * 70)
    for col in ["CALL_TYPE", "DAYTYPE"]:
        if col in df_full.columns:
            vc = df_full[col].astype(str).value_counts(dropna=False).head(10)
            w(f"-- {col} --")
            w(vc.to_string())
            w()

    if "hour" in df_full.columns:
        w("[5] 出发小时分布")
        w("-" * 70)
        vc = df_full["hour"].value_counts().sort_index()
        w(vc.to_string())
        w()
    if "weekday" in df_full.columns:
        w("[6] 出发星期分布 (0=周一)")
        w("-" * 70)
        vc = df_full["weekday"].value_counts().sort_index()
        w(vc.to_string())
        w()

    w("[7] 抽样样本前 5 行预览 (省略 POLYLINE_ARR)")
    w("-" * 70)
    preview_cols = [
        c for c in df_sample.columns
        if c not in ("POLYLINE_ARR",)
    ]
    w(df_sample[preview_cols].head().to_string())

    with open(CLEANING_REPORT, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    print(f"[OK] 已写出清洗报告: {CLEANING_REPORT}")


if __name__ == "__main__":
    main()
