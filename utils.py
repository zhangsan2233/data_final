"""共享工具函数模块。

封装了：
1. 路径常量与目录管理；
2. POLYLINE 解析与轨迹特征计算（haversine、累计距离、弯曲度等）；
3. 中文/英文绘图字体设置（matplotlib 默认无 CJK，因此图中统一用英文标签）；
4. 进度日志小工具，避免依赖 tqdm；
5. parquet/pkl 兼容读写。
"""

from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from contextlib import contextmanager
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DATA_CSV = os.path.join(ROOT, "train.csv")
OUTPUT_DIR = os.path.join(ROOT, "output")
CLEAN_DIR = os.path.join(OUTPUT_DIR, "cleaned")
EDA_DIR = os.path.join(OUTPUT_DIR, "eda")
TASK1_DIR = os.path.join(OUTPUT_DIR, "task1")
TASK2_DIR = os.path.join(OUTPUT_DIR, "task2")
TASK3_DIR = os.path.join(OUTPUT_DIR, "task3")
TASK4_DIR = os.path.join(OUTPUT_DIR, "task4")

CLEANED_PARQUET = os.path.join(CLEAN_DIR, "cleaned_sample.parquet")
CLEANED_PICKLE = os.path.join(CLEAN_DIR, "cleaned_sample.pkl")
CLEANING_REPORT = os.path.join(CLEAN_DIR, "cleaning_report.txt")

# 数据采样规模：1.94GB CSV 全量加载内存压力大，统一抽样到该量级，
# 既保留代表性，又避免训练几小时不收敛。
SAMPLE_SIZE = 200_000
RANDOM_STATE = 42

# Porto 大致的经纬度边界（用于过滤异常 GPS 点）。
PORTO_BBOX = {
    "lon_min": -8.80,
    "lon_max": -8.45,
    "lat_min": 41.05,
    "lat_max": 41.30,
}


def ensure_dirs(*dirs: str) -> None:
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def setup_matplotlib() -> None:
    """统一设置 matplotlib 风格，并尝试启用 CJK 字体（找不到也不抛错）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "PingFang SC",
        "WenQuanYi Zen Hei",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), None)
    if chosen:
        plt.rcParams["font.family"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 130
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3


@contextmanager
def timer(label: str):
    t0 = time.time()
    print(f"[START] {label}", flush=True)
    try:
        yield
    finally:
        print(f"[DONE]  {label}  ({time.time() - t0:.2f}s)", flush=True)


# ---------- POLYLINE 解析 ----------

def parse_polyline(s: str) -> np.ndarray:
    """把 POLYLINE 字符串解析成形状 (N, 2) 的 ndarray，列顺序 [lon, lat]。

    若解析失败或为空，返回 shape (0, 2) 的数组。
    """
    if not isinstance(s, str) or len(s) < 4:
        return np.empty((0, 2), dtype=np.float32)
    try:
        pts = json.loads(s)
    except Exception:
        return np.empty((0, 2), dtype=np.float32)
    if not pts:
        return np.empty((0, 2), dtype=np.float32)
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)
    return arr


# ---------- 距离与几何特征 ----------

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lon1, lat1, lon2, lat2) -> np.ndarray | float:
    """支持标量与 ndarray 的 haversine 距离 (km)。"""
    lon1 = np.radians(lon1)
    lat1 = np.radians(lat1)
    lon2 = np.radians(lon2)
    lat2 = np.radians(lat2)
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def segment_distances_km(poly: np.ndarray) -> np.ndarray:
    """逐段距离，长度为 len(poly) - 1。poly 的列顺序为 [lon, lat]。"""
    if len(poly) < 2:
        return np.zeros(0, dtype=np.float32)
    return haversine_km(poly[:-1, 0], poly[:-1, 1], poly[1:, 0], poly[1:, 1]).astype(np.float32)


def trajectory_features(poly: np.ndarray) -> dict:
    """从单条轨迹计算关键统计特征。"""
    n = len(poly)
    feat = {
        "n_points": n,
        "duration_sec": max(0, (n - 1) * 15) if n > 0 else 0,
    }
    if n == 0:
        feat.update({
            "start_lon": np.nan, "start_lat": np.nan,
            "end_lon": np.nan, "end_lat": np.nan,
            "path_km": 0.0, "straight_km": 0.0,
            "max_speed_kmh": 0.0, "mean_speed_kmh": 0.0,
            "straight_ratio": np.nan, "curvature": 0.0,
        })
        return feat
    seg = segment_distances_km(poly)
    path_km = float(seg.sum())
    straight_km = float(haversine_km(poly[0, 0], poly[0, 1], poly[-1, 0], poly[-1, 1]))
    speed = seg / (15.0 / 3600.0)  # km/h
    feat.update({
        "start_lon": float(poly[0, 0]), "start_lat": float(poly[0, 1]),
        "end_lon": float(poly[-1, 0]), "end_lat": float(poly[-1, 1]),
        "path_km": path_km,
        "straight_km": straight_km,
        "max_speed_kmh": float(speed.max()) if len(speed) else 0.0,
        "mean_speed_kmh": float(speed.mean()) if len(speed) else 0.0,
        # 直线距离 / 路径距离，越小说明越绕，越接近 1 越接近直线
        "straight_ratio": float(straight_km / path_km) if path_km > 1e-6 else np.nan,
        # 曲率近似：方向变化总和（弧度）
        "curvature": float(_curvature(poly)),
    })
    return feat


def _curvature(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    v = np.diff(poly, axis=0)
    norms = np.linalg.norm(v, axis=1)
    norms[norms < 1e-12] = 1e-12
    v_unit = v / norms[:, None]
    dots = np.sum(v_unit[:-1] * v_unit[1:], axis=1)
    dots = np.clip(dots, -1.0, 1.0)
    angles = np.arccos(dots)
    return float(angles.sum())


# ---------- 轨迹相似度 ----------

def resample_polyline(poly: np.ndarray, k: int = 32) -> np.ndarray:
    """把轨迹等比例重采样为 k 个点 (k, 2)，便于做向量化相似度。"""
    n = len(poly)
    if n == 0:
        return np.zeros((k, 2), dtype=np.float32)
    if n == 1:
        return np.tile(poly[0], (k, 1)).astype(np.float32)
    seg = segment_distances_km(poly)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total <= 1e-9:
        return np.tile(poly[0], (k, 1)).astype(np.float32)
    targets = np.linspace(0.0, total, k)
    idx = np.searchsorted(cum, targets, side="right") - 1
    idx = np.clip(idx, 0, n - 2)
    seg_len = cum[idx + 1] - cum[idx]
    seg_len[seg_len < 1e-12] = 1e-12
    t = (targets - cum[idx]) / seg_len
    out = poly[idx] + t[:, None] * (poly[idx + 1] - poly[idx])
    return out.astype(np.float32)


def dtw_distance(a: np.ndarray, b: np.ndarray, window: int | None = None) -> float:
    """简化版 DTW，用于精排阶段。对长度限制较严，建议 a/b <= 64 点。"""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return float("inf")
    if window is None:
        window = max(n, m)
    INF = np.float32(1e18)
    dp = np.full((n + 1, m + 1), INF, dtype=np.float32)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, i - window)
        j_hi = min(m, i + window)
        for j in range(j_lo, j_hi + 1):
            cost = float(haversine_km(a[i - 1, 0], a[i - 1, 1], b[j - 1, 0], b[j - 1, 1]))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m])


def hausdorff_km(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    # 使用 haversine 在矩阵层面计算
    lat1 = np.radians(a[:, 1])[:, None]
    lon1 = np.radians(a[:, 0])[:, None]
    lat2 = np.radians(b[:, 1])[None, :]
    lon2 = np.radians(b[:, 0])[None, :]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    d = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    return float(max(d.min(axis=1).max(), d.min(axis=0).max()))


# ---------- IO ----------

def save_dataframe(df: pd.DataFrame, parquet_path: str, pickle_path: str) -> str:
    """优先保存为 parquet，若 pyarrow 缺失则降级保存为 pickle。返回实际保存路径。"""
    try:
        df.to_parquet(parquet_path, index=False)
        return parquet_path
    except Exception as e:
        print(f"[WARN] parquet 保存失败 ({e})，降级使用 pickle。", flush=True)
        with open(pickle_path, "wb") as f:
            pickle.dump(df, f)
        return pickle_path


def _norm_poly(seq) -> np.ndarray:
    """把 POLYLINE_ARR 列里各种格式统一成 shape (N, 2) float32。

    pyarrow 把 list<list<float>> 写入 parquet 后再读回，会变成：
        numpy.ndarray  shape=(N,)  dtype=object，每个元素是 shape=(2,) float64 数组
    而不是预期的 shape=(N, 2) float32。这里统一处理该情况。
    """
    if seq is None or (isinstance(seq, float) and np.isnan(seq)):
        return np.empty((0, 2), dtype=np.float32)

    obj = seq
    if isinstance(obj, str):
        s = obj.strip()
        if not s:
            return np.empty((0, 2), dtype=np.float32)
        try:
            obj = json.loads(s)
        except Exception:
            return np.empty((0, 2), dtype=np.float32)

    # ---- 关键修复 ----
    # pyarrow round-trip 后：ndarray(dtype=object) 其元素为 1-D 长度 2 的数组
    if isinstance(obj, np.ndarray) and obj.dtype == object:
        try:
            obj = np.stack(obj)          # -> (N, 2)  float64
        except Exception:
            return np.empty((0, 2), dtype=np.float32)

    try:
        arr = np.asarray(obj, dtype=np.float32)
    except Exception:
        return np.empty((0, 2), dtype=np.float32)

    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if arr.ndim == 1:
        if arr.size % 2 != 0:
            return np.empty((0, 2), dtype=np.float32)
        arr = arr.reshape(-1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)

    mask = np.isfinite(arr).all(axis=1)
    arr = arr[mask]
    if len(arr) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return arr.astype(np.float32, copy=False)


def load_cleaned() -> pd.DataFrame:
    """读取清洗后样本，优先 parquet，失败则 pickle。
    自动把 POLYLINE_ARR 列归一化为 shape (N, 2) float32 的 ndarray。
    """
    df: pd.DataFrame | None = None
    if os.path.exists(CLEANED_PARQUET):
        try:
            df = pd.read_parquet(CLEANED_PARQUET)
        except Exception:
            pass
    if df is None and os.path.exists(CLEANED_PICKLE):
        with open(CLEANED_PICKLE, "rb") as f:
            df = pickle.load(f)
    if df is None:
        raise FileNotFoundError(
            "清洗后数据不存在，请先运行 code/01_clean.py"
        )
    # 归一化 POLYLINE_ARR（兼容 parquet/pkl 往返的各种格式）
    if "POLYLINE_ARR" in df.columns:
        df["POLYLINE_ARR"] = df["POLYLINE_ARR"].map(_norm_poly)
    return df


def progress(iterable: Iterable, total: int | None = None, every: int = 10000, label: str = "") -> Iterable:
    """避免依赖 tqdm 的轻量进度打印。"""
    if total is None:
        try:
            total = len(iterable)  # type: ignore[arg-type]
        except TypeError:
            total = -1
    t0 = time.time()
    for i, x in enumerate(iterable, 1):
        yield x
        if i % every == 0:
            elapsed = time.time() - t0
            rate = i / max(elapsed, 1e-6)
            eta = (total - i) / max(rate, 1e-6) if total and total > 0 else float("nan")
            print(
                f"  {label} {i}/{total if total > 0 else '?'} "
                f"| {rate:.0f}/s | elapsed {elapsed:.1f}s | eta {eta:.1f}s",
                flush=True,
            )
    print(f"  {label} done. total {time.time() - t0:.2f}s", flush=True)
