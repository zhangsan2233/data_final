"""任务 3：终点预测。

设置：
- 仅保留 n_points >= 10 的轨迹；
- 对每条轨迹分别取 20% / 40% / 60% 前缀，构建 3 套训练集；
- 同时尝试两类目标:
  (A) 经纬度回归: 直接预测 (end_lon, end_lat)，用 Haversine 距离评估；
  (B) 网格分类: 用 K-Means 把终点聚成 K 个簇，预测簇号 + 用簇心作为预测点；
- 每种 setting 比较多个模型: Linear/Ridge、RandomForest、LightGBM。

输出：
- output/task3/predictions.csv             不同 setting+模型的预测样本
- output/task3/metrics.csv                 误差指标对比
- output/task3/figs/error_by_prefix.png    前缀长度 vs 平均误差曲线
- output/task3/figs/scatter_*.png          预测点 vs 真终点散点
- output/task3/models/*.joblib             保留的模型文件
"""

from __future__ import annotations

import os
import sys
from io import StringIO
from typing import Dict

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor

from utils import (
    EARTH_RADIUS_KM,
    RANDOM_STATE,
    TASK3_DIR,
    ensure_dirs,
    haversine_km,
    load_cleaned,
    setup_matplotlib,
    timer,
    segment_distances_km,
)

setup_matplotlib()


PREFIX_RATIOS = [0.2, 0.4, 0.6]
N_SAMPLES = 50_000   # 适当减小以避免 WinError 1450（Windows 系统句柄/内存耗尽）
N_GRID = 100         # 终点网格分类的簇数
TEST_SIZE = 0.2


def to_array(seq) -> np.ndarray:
    """load_cleaned() 已通过 _norm_poly 归一化，直接 view 即可。"""
    if isinstance(seq, np.ndarray):
        return seq.astype(np.float32, copy=False)
    from utils import _norm_poly
    return _norm_poly(seq)


def prefix_features(poly: np.ndarray, ratio: float, hour: int, weekday: int) -> dict:
    n = len(poly)
    cut = max(2, int(round(n * ratio)))
    pre = poly[:cut]
    seg = segment_distances_km(pre)
    speed = seg / (15.0 / 3600.0) if len(seg) else np.array([0.0], dtype=np.float32)
    direction_changes = 0
    if len(pre) >= 3:
        v = np.diff(pre, axis=0)
        norms = np.linalg.norm(v, axis=1)
        norms[norms < 1e-12] = 1e-12
        v_unit = v / norms[:, None]
        dots = np.clip(np.sum(v_unit[:-1] * v_unit[1:], axis=1), -1.0, 1.0)
        angles = np.arccos(dots)
        direction_changes = int((angles > np.pi / 6).sum())
    bearing = float(np.arctan2(pre[-1, 1] - pre[0, 1], pre[-1, 0] - pre[0, 0]))
    return {
        "start_lon": float(pre[0, 0]),
        "start_lat": float(pre[0, 1]),
        "last_lon": float(pre[-1, 0]),
        "last_lat": float(pre[-1, 1]),
        "prefix_path_km": float(seg.sum()),
        "prefix_straight_km": float(haversine_km(pre[0, 0], pre[0, 1], pre[-1, 0], pre[-1, 1])),
        "prefix_mean_speed": float(speed.mean()) if len(speed) else 0.0,
        "prefix_max_speed": float(speed.max()) if len(speed) else 0.0,
        "prefix_n_points": int(cut),
        "prefix_duration_sec": float(max(0, (cut - 1) * 15)),
        "direction_changes": direction_changes,
        "bearing": bearing,
        "hour": int(hour) if pd.notna(hour) else 0,
        "weekday": int(weekday) if pd.notna(weekday) else 0,
    }


def build_dataset(df: pd.DataFrame, ratio: float) -> pd.DataFrame:
    rows = []
    for i, p in enumerate(df["POLYLINE_ARR"].tolist()):
        poly = to_array(p)
        if len(poly) < 10:
            continue
        feat = prefix_features(
            poly, ratio,
            df["hour"].iat[i], df["weekday"].iat[i],
        )
        feat["end_lon"] = float(poly[-1, 0])
        feat["end_lat"] = float(poly[-1, 1])
        feat["TRIP_ID"] = df["TRIP_ID"].iat[i]
        rows.append(feat)
    return pd.DataFrame(rows)


FEAT_COLS = [
    "start_lon", "start_lat", "last_lon", "last_lat",
    "prefix_path_km", "prefix_straight_km",
    "prefix_mean_speed", "prefix_max_speed",
    "prefix_n_points", "prefix_duration_sec",
    "direction_changes", "bearing",
    "hour", "weekday",
]


def regression_eval(name: str, model, X_tr, y_tr, X_te, y_te) -> Dict:
    if isinstance(model, MultiOutputRegressor):
        m = model
    else:
        # 大多数 sklearn 回归器原生支持多输出，否则包装一下
        m = MultiOutputRegressor(model)
    m.fit(X_tr, y_tr)
    pred = m.predict(X_te)
    err_km = haversine_km(pred[:, 0], pred[:, 1], y_te[:, 0], y_te[:, 1])
    return {
        "name": name,
        "mean_km": float(np.mean(err_km)),
        "median_km": float(np.median(err_km)),
        "p90_km": float(np.quantile(err_km, 0.9)),
        "p95_km": float(np.quantile(err_km, 0.95)),
        "model": m,
        "pred": pred,
        "err_km": err_km,
    }


def main() -> None:
    ensure_dirs(TASK3_DIR, os.path.join(TASK3_DIR, "figs"), os.path.join(TASK3_DIR, "models"))
    metrics_csv = os.path.join(TASK3_DIR, "metrics.csv")
    if os.path.exists(metrics_csv):
        print("[SKIP] 任务 3 已生成结果。")
        return

    df = load_cleaned()
    df = df.dropna(subset=["start_lon", "start_lat", "end_lon", "end_lat"]).reset_index(drop=True)
    if len(df) > N_SAMPLES:
        df = df.sample(n=N_SAMPLES, random_state=RANDOM_STATE).reset_index(drop=True)
    print(f"[INFO] 任务 3 使用样本数: {len(df)}")

    all_metrics = []
    pred_records = []

    for ratio in PREFIX_RATIOS:
        with timer(f"前缀比例 {int(ratio * 100)}%: 构建数据集"):
            ds = build_dataset(df, ratio)

        X = ds[FEAT_COLS].to_numpy(dtype=np.float64)
        y = ds[["end_lon", "end_lat"]].to_numpy(dtype=np.float64)
        ids = ds["TRIP_ID"].to_numpy()

        X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(
            X, y, ids, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        )

        # 基线 1: 用 last point 作为预测
        pred_last = X_te[:, [2, 3]]
        err_last = haversine_km(pred_last[:, 0], pred_last[:, 1], y_te[:, 0], y_te[:, 1])
        all_metrics.append({
            "ratio": ratio, "task": "regression", "name": "Baseline-LastPoint",
            "mean_km": float(np.mean(err_last)), "median_km": float(np.median(err_last)),
            "p90_km": float(np.quantile(err_last, 0.9)), "p95_km": float(np.quantile(err_last, 0.95)),
        })

        with timer(f"前缀{int(ratio*100)}% 回归: Ridge"):
            r = regression_eval("Ridge", Ridge(alpha=1.0, random_state=RANDOM_STATE),
                                X_tr, y_tr, X_te, y_te)
            joblib.dump(r["model"], os.path.join(TASK3_DIR, "models", f"ridge_p{int(ratio*100)}.joblib"))
            all_metrics.append({"ratio": ratio, "task": "regression", **{k: r[k] for k in ["name", "mean_km", "median_km", "p90_km", "p95_km"]}})

        with timer(f"前缀{int(ratio*100)}% 回归: RandomForest"):
            r = regression_eval(
                "RandomForest",
                RandomForestRegressor(
                    n_estimators=150, max_depth=20,
                    n_jobs=2, random_state=RANDOM_STATE,
                ),
                X_tr, y_tr, X_te, y_te,
            )
            joblib.dump(r["model"], os.path.join(TASK3_DIR, "models", f"rf_p{int(ratio*100)}.joblib"))
            all_metrics.append({"ratio": ratio, "task": "regression", **{k: r[k] for k in ["name", "mean_km", "median_km", "p90_km", "p95_km"]}})
            best_pred = r["pred"]
            best_err = r["err_km"]
            best_name = "RandomForest"

        try:
            import lightgbm as lgb
            with timer(f"前缀{int(ratio*100)}% 回归: LightGBM"):
                base = lgb.LGBMRegressor(
                    n_estimators=800, learning_rate=0.05,
                    num_leaves=63, subsample=0.9, colsample_bytree=0.9,
                    random_state=RANDOM_STATE, n_jobs=2, verbose=-1,
                )
                m = MultiOutputRegressor(base)
                m.fit(X_tr, y_tr)
                pred = m.predict(X_te)
                err = haversine_km(pred[:, 0], pred[:, 1], y_te[:, 0], y_te[:, 1])
                joblib.dump(m, os.path.join(TASK3_DIR, "models", f"lgbm_p{int(ratio*100)}.joblib"))
                all_metrics.append({
                    "ratio": ratio, "task": "regression", "name": "LightGBM",
                    "mean_km": float(np.mean(err)), "median_km": float(np.median(err)),
                    "p90_km": float(np.quantile(err, 0.9)), "p95_km": float(np.quantile(err, 0.95)),
                })
                if np.mean(err) < np.mean(best_err):
                    best_pred = pred
                    best_err = err
                    best_name = "LightGBM"
        except Exception as e:
            print(f"[WARN] LightGBM 不可用: {e}")

        # 网格分类
        with timer(f"前缀{int(ratio*100)}% 分类: KMeans + RF Classifier"):
            km = MiniBatchKMeans(n_clusters=N_GRID, random_state=RANDOM_STATE, n_init=10, batch_size=4096)
            cls_train = km.fit_predict(y_tr)
            cls_test = km.predict(y_te)
            clf = RandomForestClassifier(
                n_estimators=150, max_depth=20, n_jobs=2, random_state=RANDOM_STATE,
            )
            clf.fit(X_tr, cls_train)
            pred_cls = clf.predict(X_te)
            acc = accuracy_score(cls_test, pred_cls)
            pred_xy = km.cluster_centers_[pred_cls]
            err_cls = haversine_km(pred_xy[:, 0], pred_xy[:, 1], y_te[:, 0], y_te[:, 1])
            joblib.dump((km, clf), os.path.join(TASK3_DIR, "models", f"grid_clf_p{int(ratio*100)}.joblib"))
            all_metrics.append({
                "ratio": ratio, "task": "classification",
                "name": f"KMeans{N_GRID}+RFClf", "accuracy": float(acc),
                "mean_km": float(np.mean(err_cls)), "median_km": float(np.median(err_cls)),
                "p90_km": float(np.quantile(err_cls, 0.9)),
                "p95_km": float(np.quantile(err_cls, 0.95)),
            })

        # 写若干预测样本以便报告引用
        sample_n = min(500, len(y_te))
        idx = np.random.default_rng(RANDOM_STATE).choice(len(y_te), size=sample_n, replace=False)
        for i in idx:
            pred_records.append({
                "ratio": ratio, "TRIP_ID": id_te[i], "best_model": best_name,
                "true_end_lon": float(y_te[i, 0]), "true_end_lat": float(y_te[i, 1]),
                "pred_end_lon": float(best_pred[i, 0]), "pred_end_lat": float(best_pred[i, 1]),
                "err_km": float(best_err[i]),
            })

        # 散点图
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_te[:, 0], y_te[:, 1], s=4, alpha=0.25, color="#4C78A8", label="True")
        ax.scatter(best_pred[:, 0], best_pred[:, 1], s=4, alpha=0.25, color="#E45756", label="Pred")
        ax.set_title(f"Endpoint scatter (prefix={int(ratio*100)}%, {best_name})")
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_aspect("equal", adjustable="box")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(TASK3_DIR, "figs", f"scatter_p{int(ratio*100)}.png"))
        plt.close(fig)

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8")
    pd.DataFrame(pred_records).to_csv(os.path.join(TASK3_DIR, "predictions.csv"), index=False, encoding="utf-8")

    # 前缀长度 vs 误差曲线
    reg = metrics_df[metrics_df["task"] == "regression"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, g in reg.groupby("name"):
        g = g.sort_values("ratio")
        ax.plot(g["ratio"], g["mean_km"], marker="o", label=name)
    ax.set_xlabel("prefix ratio")
    ax.set_ylabel("mean haversine error (km)")
    ax.set_title("Endpoint prediction: mean error vs prefix length")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(TASK3_DIR, "figs", "error_by_prefix.png"))
    plt.close(fig)

    # 写文字摘要
    write_summary(metrics_df)


def write_summary(df: pd.DataFrame) -> None:
    buf = StringIO()
    w = lambda s="": buf.write(str(s) + "\n")
    w("=" * 70)
    w("任务 3 - 终点预测 指标汇总")
    w("=" * 70)
    w(df.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    w()
    w("[报告写作建议]")
    w(" - 横向对比 Baseline-LastPoint 与各模型，可看出特征工程 + 模型带来的提升")
    w(" - 纵向对比前缀 20% / 40% / 60%，验证『前缀越长误差越小』的直觉")
    w(" - 同步引用 figs/error_by_prefix.png 与 figs/scatter_p*.png")
    w(" - 比较回归与分类（KMeans+RFClf）的误差，讨论二者各自的局限性")

    with open(os.path.join(TASK3_DIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(buf.getvalue())


if __name__ == "__main__":
    main()
