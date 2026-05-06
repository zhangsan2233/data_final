"""任务 2：异常轨迹检测。

流程:
1. 从清洗样本里取 N_BASE (默认 8000) 条作为正常基础数据；
2. 注入 4 类异常 (合计占 ~8%)，并打上 0/1 标签：
   - jump      : GPS 跳变 - 在中段插入一个远点
   - speeding  : 不合理高速 - 把若干段的步长放大
   - detour    : 路径绕行 - 在中段插入一段大角度迂回
   - truncated : 轨迹截断 - 直接砍掉后半段并把终点偏移
3. 重新计算每条轨迹的检测特征 (max_speed, path_km, straight_ratio, curvature 等)；
4. 比较多种检测方法:
   - IsolationForest, LocalOutlierFactor, OneClassSVM (无监督)
   - RandomForest, LightGBM (有监督，10 折交叉验证)
5. 输出 Precision / Recall / F1 / AUROC + 前 10 条异常的人工分析。

输出:
- output/task2/anomaly_dataset.parquet  注入异常后的数据集 (含标签)
- output/task2/metrics.csv              所有方法的指标
- output/task2/top10_analysis.txt       Top-10 案例分析
- output/task2/figs/*.png               若干异常类型的轨迹示例图
"""

from __future__ import annotations

import os
import sys
from io import StringIO
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from utils import (
    PORTO_BBOX,
    RANDOM_STATE,
    TASK2_DIR,
    ensure_dirs,
    load_cleaned,
    save_dataframe,
    setup_matplotlib,
    timer,
    trajectory_features,
)

setup_matplotlib()


N_BASE = 8000
ANOMALY_RATE = 0.08
RNG = np.random.default_rng(RANDOM_STATE)


def to_array(seq) -> np.ndarray:
    """load_cleaned() 已通过 _norm_poly 归一化，直接 view 即可。"""
    if isinstance(seq, np.ndarray):
        return seq.astype(np.float32, copy=False)
    from utils import _norm_poly
    return _norm_poly(seq)


# ---------- 异常注入 ----------

def inject_jump(poly: np.ndarray) -> np.ndarray:
    out = poly.copy()
    if len(out) < 5:
        return out
    i = RNG.integers(2, len(out) - 2)
    # 在 i 位置插入一个远离当前点 0.05~0.1 度（约 5–11 km）的跳变点
    delta = RNG.uniform(-1, 1, size=2) * RNG.uniform(0.05, 0.10)
    out[i] = out[i] + delta
    return out


def inject_speeding(poly: np.ndarray) -> np.ndarray:
    out = poly.copy()
    if len(out) < 6:
        return out
    n = len(out)
    # 选连续 2~4 个段，把后续点位移放大 3~6 倍
    s = RNG.integers(1, n - 4)
    e = s + RNG.integers(2, 5)
    direction = out[s] - out[s - 1]
    factor = RNG.uniform(3.0, 6.0)
    out[s:e] = out[s - 1] + direction * factor * np.arange(1, e - s + 1)[:, None]
    return out


def inject_detour(poly: np.ndarray) -> np.ndarray:
    out = poly.copy()
    if len(out) < 8:
        return out
    n = len(out)
    s = RNG.integers(2, n - 3)
    # 在 s 处插入一段绕行，向法向偏移然后再折回
    direction = out[s] - out[s - 1]
    if np.linalg.norm(direction) < 1e-6:
        direction = np.array([1e-3, 0.0], dtype=np.float32)
    normal = np.array([-direction[1], direction[0]], dtype=np.float32)
    normal = normal / (np.linalg.norm(normal) + 1e-9)
    detour_pts = []
    for k in range(1, 6):
        detour_pts.append(out[s] + normal * 0.02 * k * RNG.choice([-1, 1]))
    detour_pts = np.array(detour_pts, dtype=np.float32)
    out = np.concatenate([out[:s + 1], detour_pts, out[s + 1:]], axis=0)
    return out


def inject_truncated(poly: np.ndarray) -> np.ndarray:
    out = poly.copy()
    if len(out) < 8:
        return out
    n = len(out)
    cut = RNG.integers(n // 3, max(n // 3 + 1, 2 * n // 3))
    truncated = out[:cut].copy()
    # 顺手把终点再偏移一点，模拟“偏移异常”
    delta = RNG.uniform(-1, 1, size=2) * 0.02
    truncated[-1] = truncated[-1] + delta
    return truncated


INJECTORS = {
    "jump": inject_jump,
    "speeding": inject_speeding,
    "detour": inject_detour,
    "truncated": inject_truncated,
}


def inject_anomalies(polys: List[np.ndarray]) -> Tuple[List[np.ndarray], np.ndarray, List[str]]:
    n = len(polys)
    n_anom = int(round(n * ANOMALY_RATE))
    idx = RNG.choice(n, size=n_anom, replace=False)
    types = list(INJECTORS.keys())
    labels = np.zeros(n, dtype=np.int8)
    types_col = ["normal"] * n
    new_polys = list(polys)
    for k, i in enumerate(idx):
        t = types[k % len(types)]
        new_polys[i] = INJECTORS[t](polys[i])
        labels[i] = 1
        types_col[i] = t
    return new_polys, labels, types_col


# ---------- 特征工程 ----------

FEAT_COLS = [
    "n_points", "duration_sec", "path_km", "straight_km",
    "max_speed_kmh", "mean_speed_kmh", "straight_ratio", "curvature",
    "speed_std", "max_segment_km", "max_turn_rad", "n_zero_steps",
]


def extra_features(poly: np.ndarray) -> dict:
    """额外的、对异常更敏感的特征。"""
    if len(poly) < 2:
        return {"speed_std": 0.0, "max_segment_km": 0.0, "max_turn_rad": 0.0, "n_zero_steps": 0}
    from utils import segment_distances_km
    seg = segment_distances_km(poly)
    speed = seg / (15.0 / 3600.0)
    out = {
        "speed_std": float(speed.std()),
        "max_segment_km": float(seg.max()),
        "n_zero_steps": int((seg < 1e-4).sum()),
    }
    if len(poly) >= 3:
        v = np.diff(poly, axis=0)
        norms = np.linalg.norm(v, axis=1)
        norms[norms < 1e-12] = 1e-12
        v_unit = v / norms[:, None]
        dots = np.clip(np.sum(v_unit[:-1] * v_unit[1:], axis=1), -1.0, 1.0)
        angles = np.arccos(dots)
        out["max_turn_rad"] = float(angles.max())
    else:
        out["max_turn_rad"] = 0.0
    return out


def build_feature_matrix(polys: List[np.ndarray]) -> pd.DataFrame:
    rows = []
    for p in polys:
        base = trajectory_features(p)
        base.update(extra_features(p))
        rows.append(base)
    return pd.DataFrame(rows)


# ---------- 建模与评估 ----------

def eval_unsupervised(name: str, scores: np.ndarray, y: np.ndarray) -> Dict:
    """scores: 越大越异常。基于 95% 分位作为阈值给出 F1。"""
    thr = np.quantile(scores, 1 - ANOMALY_RATE)
    pred = (scores >= thr).astype(int)
    return {
        "method": name,
        "supervised": False,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "auroc": roc_auc_score(y, scores),
        "ap": average_precision_score(y, scores),
    }


def eval_supervised(name: str, model, X: np.ndarray, y: np.ndarray) -> Dict:
    """5 折 CV，得到 oof 概率后再算指标，避免过拟合。"""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(X, y):
        from copy import deepcopy
        m = deepcopy(model)
        m.fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
    pred = (oof >= 0.5).astype(int)
    return {
        "method": name,
        "supervised": True,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "auroc": roc_auc_score(y, oof),
        "ap": average_precision_score(y, oof),
    }


# ---------- 可视化 ----------

def plot_anomaly_examples(polys, labels, types, save_dir: str) -> None:
    chosen = {}
    for i, t in enumerate(types):
        if t != "normal" and t not in chosen:
            chosen[t] = i
        if len(chosen) == 4:
            break
    if not chosen:
        return
    fig, axes = plt.subplots(1, len(chosen), figsize=(4.5 * len(chosen), 4.2))
    if len(chosen) == 1:
        axes = [axes]
    for ax, (t, idx) in zip(axes, chosen.items()):
        p = polys[idx]
        ax.plot(p[:, 0], p[:, 1], color="#E45756", lw=1.4)
        ax.scatter(p[0, 0], p[0, 1], color="#54A24B", s=40, zorder=5)
        ax.scatter(p[-1, 0], p[-1, 1], color="#000", s=40, marker="X", zorder=5)
        ax.set_title(f"{t}")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Injected anomaly examples (start=green, end=black X)")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "figs", "anomaly_examples.png"))
    plt.close(fig)


def main() -> None:
    ensure_dirs(TASK2_DIR, os.path.join(TASK2_DIR, "figs"))
    metrics_csv = os.path.join(TASK2_DIR, "metrics.csv")
    if os.path.exists(metrics_csv) and os.path.exists(os.path.join(TASK2_DIR, "top10_analysis.txt")):
        print("[SKIP] 任务 2 已生成结果。")
        return

    df = load_cleaned()
    df = df.dropna(subset=["start_lon", "start_lat"]).reset_index(drop=True)
    df = df.sample(n=min(N_BASE, len(df)), random_state=RANDOM_STATE).reset_index(drop=True)
    polys = [to_array(p) for p in df["POLYLINE_ARR"].tolist()]

    with timer("注入异常"):
        polys2, labels, types_col = inject_anomalies(polys)
        print(f"  正常 {(labels == 0).sum()}, 异常 {(labels == 1).sum()}")

    with timer("特征工程"):
        feat = build_feature_matrix(polys2)
        feat["TRIP_ID"] = df["TRIP_ID"].values
        feat["label"] = labels
        feat["anomaly_type"] = types_col

    save_dataframe(
        feat, os.path.join(TASK2_DIR, "anomaly_dataset.parquet"),
        os.path.join(TASK2_DIR, "anomaly_dataset.pkl"),
    )

    X = feat[FEAT_COLS].fillna(0).to_numpy(dtype=np.float64)
    y = feat["label"].to_numpy(dtype=np.int64)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    results = []

    with timer("无监督: IsolationForest"):
        iso = IsolationForest(
            n_estimators=400, contamination=ANOMALY_RATE,
            random_state=RANDOM_STATE, n_jobs=2,
        ).fit(Xs)
        s = -iso.score_samples(Xs)
        results.append(eval_unsupervised("IsolationForest", s, y))
        feat["score_iforest"] = s

    with timer("无监督: LocalOutlierFactor"):
        lof = LocalOutlierFactor(n_neighbors=35, contamination=ANOMALY_RATE, n_jobs=2)
        # negative_outlier_factor_ 越负越异常 => 取负
        lof.fit_predict(Xs)
        s = -lof.negative_outlier_factor_
        results.append(eval_unsupervised("LocalOutlierFactor", s, y))
        feat["score_lof"] = s

    with timer("无监督: OneClassSVM"):
        # OCSVM 在 8000 量级可接受；scale gamma 提升数值稳定性
        ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=ANOMALY_RATE)
        ocsvm.fit(Xs)
        s = -ocsvm.score_samples(Xs)
        results.append(eval_unsupervised("OneClassSVM", s, y))
        feat["score_ocsvm"] = s

    with timer("有监督: RandomForest (5-fold CV)"):
        rf = RandomForestClassifier(
            n_estimators=500, max_depth=None, n_jobs=2,
            class_weight="balanced", random_state=RANDOM_STATE,
        )
        results.append(eval_supervised("RandomForest", rf, X, y))

    try:
        import lightgbm as lgb

        with timer("有监督: LightGBM (5-fold CV)"):
            scale_pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
            lgbm = lgb.LGBMClassifier(
                n_estimators=600, learning_rate=0.05, num_leaves=64,
                subsample=0.9, colsample_bytree=0.9,
                scale_pos_weight=scale_pos_weight,
                random_state=RANDOM_STATE, n_jobs=2, verbose=-1,
            )
            results.append(eval_supervised("LightGBM", lgbm, X, y))
    except Exception as e:
        print(f"[WARN] LightGBM 不可用: {e}")

    metrics = pd.DataFrame(results)
    metrics.to_csv(metrics_csv, index=False, encoding="utf-8")
    print(metrics.to_string(index=False))

    # Top-10 异常 (使用最强模型分数；若 LightGBM 可用则用其 oof 分数，否则 IsolationForest)
    top_score = "score_iforest"
    feat = feat.sort_values(top_score, ascending=False)
    top10 = feat.head(10)
    write_top10_analysis(top10, polys2, types_col)

    plot_anomaly_examples(polys2, labels, types_col, TASK2_DIR)


def write_top10_analysis(top10: pd.DataFrame, polys, types_col) -> None:
    buf = StringIO()
    w = lambda s="": buf.write(str(s) + "\n")
    w("=" * 70)
    w("Top-10 异常案例人工分析 (按 IsolationForest 分数排序)")
    w("=" * 70)
    w(f"列说明: TRIP_ID / 真实异常类型 / 关键特征")
    w()
    show_cols = [
        "TRIP_ID", "anomaly_type", "label",
        "max_speed_kmh", "max_segment_km",
        "path_km", "straight_ratio", "curvature",
        "max_turn_rad", "n_points", "score_iforest",
    ]
    w(top10[show_cols].to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    w()
    w("[报告写作建议]")
    w(" - 看 max_segment_km / max_speed_kmh 异常大 → 可能是 jump / speeding 类")
    w(" - 看 straight_ratio 远小于 1, curvature 高 → 绕行 detour")
    w(" - 看 n_points 偏小且 path_km / straight_km 偏离均值 → truncated 截断")
    w(" - 列出 1~2 条标签是 normal 但分数很高的样本，作为 false positive 案例")

    with open(os.path.join(TASK2_DIR, "top10_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(buf.getvalue())


if __name__ == "__main__":
    main()
