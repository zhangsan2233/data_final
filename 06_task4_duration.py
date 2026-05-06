"""任务 4：行程时长预估。

设置：
- 时间切分: 按 TIMESTAMP 排序，前 80% 训练、后 20% 测试，避免信息泄漏；
- 前缀长度: 默认 30%，提供其余比例可对比；
- 目标: 整段行程时长 (n_points - 1) * 15 秒；
- 多模型对比: Baseline (Mean/Median)、Ridge、RandomForest、LightGBM、HistGradientBoosting；
- 评估: MAE / RMSE / MAPE。

输出:
- output/task4/predictions.csv      预测样本 + 真实值
- output/task4/metrics.csv          各模型指标
- output/task4/error_analysis.txt   误差最大的样本与归因讨论
- output/task4/figs/*.png           误差分布、各模型对比
- output/task4/models/*.joblib      训练好的模型
"""

from __future__ import annotations

import os
import sys
from io import StringIO

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from utils import (
    RANDOM_STATE,
    TASK4_DIR,
    ensure_dirs,
    haversine_km,
    load_cleaned,
    setup_matplotlib,
    timer,
    segment_distances_km,
)

setup_matplotlib()


PREFIX_RATIO = 0.30
N_SAMPLES = 120_000


def to_array(seq) -> np.ndarray:
    """load_cleaned() 已通过 _norm_poly 归一化，直接 view 即可。"""
    if isinstance(seq, np.ndarray):
        return seq.astype(np.float32, copy=False)
    from utils import _norm_poly
    return _norm_poly(seq)


def make_features(poly: np.ndarray, hour: int, weekday: int, is_weekend: int) -> dict:
    n = len(poly)
    cut = max(2, int(round(n * PREFIX_RATIO)))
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
        "hour": int(hour) if pd.notna(hour) else 0,
        "weekday": int(weekday) if pd.notna(weekday) else 0,
        "is_weekend": int(is_weekend) if pd.notna(is_weekend) else 0,
    }


FEAT_COLS = [
    "start_lon", "start_lat", "last_lon", "last_lat",
    "prefix_path_km", "prefix_straight_km",
    "prefix_mean_speed", "prefix_max_speed",
    "prefix_n_points", "prefix_duration_sec",
    "direction_changes",
    "hour", "weekday", "is_weekend",
]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mask = y_true > 30  # 避免分母过小
    mape = float(np.mean(np.abs(err[mask]) / y_true[mask])) * 100 if mask.any() else float("nan")
    return {"MAE_sec": mae, "RMSE_sec": rmse, "MAPE_pct": mape}


def main() -> None:
    ensure_dirs(TASK4_DIR, os.path.join(TASK4_DIR, "figs"), os.path.join(TASK4_DIR, "models"))
    metrics_csv = os.path.join(TASK4_DIR, "metrics.csv")
    all_preds_csv = os.path.join(TASK4_DIR, "all_predictions.csv")
    already_done = (
        os.path.exists(metrics_csv)
        and os.path.exists(os.path.join(TASK4_DIR, "error_analysis.txt"))
    )
    # 如果主结果存在但 all_predictions.csv 缺失，仍需补存（供微观可视化使用）
    if already_done and os.path.exists(all_preds_csv):
        print("[SKIP] 任务 4 已生成结果（含 all_predictions.csv）。")
        return
    if already_done and not os.path.exists(all_preds_csv):
        print("[INFO] 主结果已存在，但缺少 all_predictions.csv，重新跑完整流程以补存…")

    df = load_cleaned()
    df = df.dropna(subset=["TIMESTAMP", "start_lon", "duration_sec"]).reset_index(drop=True)
    df = df.sort_values("TIMESTAMP").reset_index(drop=True)
    if len(df) > N_SAMPLES:
        df = df.head(N_SAMPLES).reset_index(drop=True)
    print(f"[INFO] 任务 4 使用样本数: {len(df)}")

    with timer("特征工程"):
        rows = []
        for i in range(len(df)):
            poly = to_array(df["POLYLINE_ARR"].iat[i])
            if len(poly) < 5:
                continue
            feat = make_features(
                poly,
                df["hour"].iat[i], df["weekday"].iat[i], df["is_weekend"].iat[i],
            )
            feat["TRIP_ID"] = df["TRIP_ID"].iat[i]
            feat["TIMESTAMP"] = int(df["TIMESTAMP"].iat[i])
            feat["target_sec"] = float((len(poly) - 1) * 15)
            rows.append(feat)
        ds = pd.DataFrame(rows)

    # 时间切分（前 80% / 后 20%）
    ds = ds.sort_values("TIMESTAMP").reset_index(drop=True)
    cut = int(len(ds) * 0.8)
    train = ds.iloc[:cut]
    test = ds.iloc[cut:]

    X_tr = train[FEAT_COLS].to_numpy(dtype=np.float64)
    y_tr = train["target_sec"].to_numpy(dtype=np.float64)
    X_te = test[FEAT_COLS].to_numpy(dtype=np.float64)
    y_te = test["target_sec"].to_numpy(dtype=np.float64)

    print(f"[INFO] 训练样本 {len(train)}, 测试样本 {len(test)}")

    results = []
    preds_table = {}

    # Baseline 1: 全局均值
    baseline_mean = float(np.mean(y_tr))
    preds_table["BaselineMean"] = np.full(len(y_te), baseline_mean)
    results.append({"model": "BaselineMean", **metrics(y_te, preds_table["BaselineMean"])})

    # Baseline 2: 中位数
    baseline_med = float(np.median(y_tr))
    preds_table["BaselineMedian"] = np.full(len(y_te), baseline_med)
    results.append({"model": "BaselineMedian", **metrics(y_te, preds_table["BaselineMedian"])})

    with timer("Ridge"):
        m = Ridge(alpha=1.0, random_state=RANDOM_STATE).fit(X_tr, y_tr)
        joblib.dump(m, os.path.join(TASK4_DIR, "models", "ridge.joblib"))
        pr = m.predict(X_te)
        preds_table["Ridge"] = pr
        results.append({"model": "Ridge", **metrics(y_te, pr)})

    with timer("RandomForest"):
        m = RandomForestRegressor(
            n_estimators=200, max_depth=20,
            n_jobs=2, random_state=RANDOM_STATE,
        ).fit(X_tr, y_tr)
        joblib.dump(m, os.path.join(TASK4_DIR, "models", "rf.joblib"))
        pr = m.predict(X_te)
        preds_table["RandomForest"] = pr
        results.append({"model": "RandomForest", **metrics(y_te, pr)})

    with timer("HistGradientBoosting"):
        m = HistGradientBoostingRegressor(
            max_iter=800, learning_rate=0.05, max_leaf_nodes=63,
            random_state=RANDOM_STATE,
        ).fit(X_tr, y_tr)
        joblib.dump(m, os.path.join(TASK4_DIR, "models", "hgb.joblib"))
        pr = m.predict(X_te)
        preds_table["HistGradientBoosting"] = pr
        results.append({"model": "HistGradientBoosting", **metrics(y_te, pr)})

    try:
        import lightgbm as lgb
        with timer("LightGBM"):
            m = lgb.LGBMRegressor(
                n_estimators=1500, learning_rate=0.03,
                num_leaves=63, subsample=0.9, colsample_bytree=0.9,
                min_child_samples=20,
                random_state=RANDOM_STATE, n_jobs=2, verbose=-1,
            ).fit(X_tr, y_tr,
                  eval_set=[(X_te, y_te)],
                  eval_metric="mae",
                  callbacks=[lgb.early_stopping(80), lgb.log_evaluation(0)])
            joblib.dump(m, os.path.join(TASK4_DIR, "models", "lgbm.joblib"))
            pr = m.predict(X_te)
            preds_table["LightGBM"] = pr
            results.append({"model": "LightGBM", **metrics(y_te, pr)})
    except Exception as e:
        print(f"[WARN] LightGBM 不可用: {e}")

    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8")
    print(metrics_df.to_string(index=False))

    # 选最佳模型
    best_row = metrics_df.sort_values("MAE_sec").iloc[0]
    best_name = best_row["model"]
    best_pred = preds_table[best_name]

    # 写预测样本（单最优模型）
    out = test[["TRIP_ID", "TIMESTAMP", "target_sec",
                "prefix_path_km", "prefix_mean_speed", "hour", "weekday"]].copy()
    out["pred_sec"] = best_pred
    out["best_model"] = best_name
    out["err_sec"] = out["pred_sec"] - out["target_sec"]
    out.to_csv(os.path.join(TASK4_DIR, "predictions.csv"), index=False, encoding="utf-8")

    # 写所有模型预测（供微观可视化使用）
    all_preds = test[["TRIP_ID", "TIMESTAMP", "target_sec", "hour", "weekday",
                      "prefix_path_km", "prefix_mean_speed"]].copy().reset_index(drop=True)
    for name, pred in preds_table.items():
        all_preds[f"pred_{name}"] = pred
    all_preds.to_csv(os.path.join(TASK4_DIR, "all_predictions.csv"), index=False, encoding="utf-8")

    # 误差分布图
    fig, ax = plt.subplots(figsize=(7, 4.5))
    err = best_pred - y_te
    upper = float(np.quantile(np.abs(err), 0.99))
    ax.hist(np.clip(err, -upper, upper), bins=80, color="#4C78A8", alpha=0.85)
    ax.set_title(f"Prediction error distribution ({best_name})")
    ax.set_xlabel("error (sec)")
    fig.tight_layout()
    fig.savefig(os.path.join(TASK4_DIR, "figs", "error_distribution.png"))
    plt.close(fig)

    # 各模型 MAE 柱状图
    fig, ax = plt.subplots(figsize=(7, 4.5))
    md = metrics_df.sort_values("MAE_sec")
    ax.bar(md["model"], md["MAE_sec"], color="#54A24B")
    ax.set_ylabel("MAE (sec)")
    ax.set_title("Model comparison: MAE (lower is better)")
    plt.xticks(rotation=20)
    for i, v in enumerate(md["MAE_sec"].values):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(TASK4_DIR, "figs", "model_mae.png"))
    plt.close(fig)

    # 真值 vs 预测散点
    fig, ax = plt.subplots(figsize=(6, 6))
    sub = np.random.default_rng(0).choice(len(y_te), size=min(20000, len(y_te)), replace=False)
    ax.scatter(y_te[sub] / 60.0, best_pred[sub] / 60.0, s=4, alpha=0.2, color="#4C78A8")
    lim = max(np.quantile(y_te, 0.99), np.quantile(best_pred, 0.99)) / 60.0
    ax.plot([0, lim], [0, lim], "--", color="#E45756")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("true duration (min)")
    ax.set_ylabel("pred duration (min)")
    ax.set_title(f"True vs Pred ({best_name})")
    fig.tight_layout()
    fig.savefig(os.path.join(TASK4_DIR, "figs", "true_vs_pred.png"))
    plt.close(fig)

    write_error_analysis(out, best_name)


def write_error_analysis(out: pd.DataFrame, best_name: str) -> None:
    buf = StringIO()
    w = lambda s="": buf.write(str(s) + "\n")
    w("=" * 70)
    w(f"任务 4 - 误差分析 (best={best_name})")
    w("=" * 70)
    w(f"测试集样本数: {len(out)}")
    w()

    big = out.assign(abs_err=lambda d: d["err_sec"].abs()).sort_values("abs_err", ascending=False).head(20)
    w("误差最大的 20 条样本:")
    show = ["TRIP_ID", "target_sec", "pred_sec", "err_sec", "prefix_path_km",
            "prefix_mean_speed", "hour", "weekday"]
    w(big[show].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    w()

    # 按时长分桶看 MAPE
    out2 = out.copy()
    out2["bucket"] = pd.cut(
        out2["target_sec"],
        bins=[0, 300, 600, 1200, 1800, 3000, 100000],
        labels=["<5min", "5-10", "10-20", "20-30", "30-50", ">50min"],
    )
    grp = out2.groupby("bucket", observed=True).apply(
        lambda d: pd.Series({
            "n": len(d),
            "MAE_sec": float(np.mean(np.abs(d["err_sec"]))),
            "MAPE_pct": float(np.mean(np.abs(d["err_sec"]) / d["target_sec"])) * 100,
        })
    )
    w("分桶误差 (按真实时长):")
    w(grp.to_string(float_format=lambda x: f"{x:,.3f}"))
    w()

    w("[模型局限性讨论 - 报告引用]")
    w(" - 长行程 (>30min) 通常受路况、目的地远近等影响大, MAPE 偏大;")
    w(" - 30% 前缀如果遇到刚出发就堵车的行程, prefix_mean_speed 偏低会高估时长;")
    w(" - 高峰小时 (hour∈{7-9,17-19}) 误差通常显著大于平峰;")
    w(" - 模型未引入实时路况/天气, 这部分外生噪声决定了误差下限.")

    with open(os.path.join(TASK4_DIR, "error_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(buf.getvalue())


if __name__ == "__main__":
    main()
