"""微观可视化 —— 单条样本级别的预测准确性展示。

对 4 个任务分别生成"放大镜式"细节图，让报告里能展示模型对具体样本的
表现，而不仅仅是宏观均值。

只读取各任务已经生成的结果文件，无需重新跑任何训练。
如果某个任务的输出不存在，对应小节会自动跳过并打印提示。

输出文件：
  output/task1/figs/micro_comparison.png    轨迹检索: 最佳 vs 最差查询的轨迹对比
  output/task2/figs/micro_anomaly_feat.png  异常检测: Top-10 异常的特征画像热力图
  output/task2/figs/micro_anomaly_traj.png  异常检测: Top-10 异常的轨迹地图
  output/task3/figs/micro_endpoint_p20.png  终点预测: 前缀 20% 下最佳/中/最差案例
  output/task3/figs/micro_endpoint_p40.png
  output/task3/figs/micro_endpoint_p60.png
  output/task4/figs/micro_duration.png      时长预估: 各模型对具体行程的预测对比
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from utils import (
    PORTO_BBOX,
    RANDOM_STATE,
    TASK1_DIR, TASK2_DIR, TASK3_DIR, TASK4_DIR,
    ensure_dirs,
    haversine_km,
    load_cleaned,
    setup_matplotlib,
    timer,
)

setup_matplotlib()

RNG = np.random.default_rng(RANDOM_STATE + 7)


# ─────────────────────────────────────────────────────────────────
# 公共工具
# ─────────────────────────────────────────────────────────────────

def load_polyline_index(df: pd.DataFrame) -> dict:
    """用 TRIP_ID → POLYLINE_ARR 建立查找字典，供后续按 ID 查轨迹。"""
    return {row["TRIP_ID"]: row["POLYLINE_ARR"] for _, row in df[["TRIP_ID", "POLYLINE_ARR"]].iterrows()}


def cut_poly(poly: np.ndarray, ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """把轨迹按比例切成前缀和后缀，均为 (N, 2) ndarray。"""
    n = len(poly)
    cut = max(2, int(round(n * ratio)))
    cut = min(cut, n - 1)
    return poly[:cut], poly[cut:]


def bbox_of(polys: list[np.ndarray], margin: float = 0.002) -> tuple:
    """给一组轨迹求外接矩形，返回 (lon_min, lon_max, lat_min, lat_max)。"""
    pts = np.concatenate(polys, axis=0)
    return (pts[:, 0].min() - margin, pts[:, 0].max() + margin,
            pts[:, 1].min() - margin, pts[:, 1].max() + margin)


# ─────────────────────────────────────────────────────────────────
# 任务 1：轨迹检索微观对比
# ─────────────────────────────────────────────────────────────────

def task1_micro(cleaned: pd.DataFrame) -> None:
    """最佳 3 条 + 最差 3 条查询的轨迹叠加图，放在一张 2×3 的 figure 里。"""
    csv = os.path.join(TASK1_DIR, "retrieval_results.csv")
    out = os.path.join(TASK1_DIR, "figs", "micro_comparison.png")
    if not os.path.exists(csv):
        print("[SKIP] task1 retrieval_results.csv 不存在"); return
    if os.path.exists(out):
        print("[SKIP] task1 micro_comparison.png 已存在"); return

    results = pd.read_csv(csv)
    poly_idx = load_polyline_index(cleaned)

    # 只看 rank==1 的结果
    top1 = results[results["rank"] == 1].sort_values("combined_score_km").reset_index(drop=True)

    # 分别取最佳 3 和最差 3
    best3 = top1.head(3)
    worst3 = top1.tail(3)

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.suptitle("Retrieval micro-comparison: Top-3 Best (row 1) vs Top-3 Worst (row 2)\n"
                 "Red=Query  Blue=Top-1 Candidate  ●=start  ★=end", fontsize=11)

    def _plot_pair(ax, row, label):
        # row 来自 itertuples()，是 namedtuple，用属性访问
        q_poly = poly_idx.get(str(row.query_trip_id))
        c_poly = poly_idx.get(str(row.cand_trip_id))
        if q_poly is None or c_poly is None or len(q_poly) < 2 or len(c_poly) < 2:
            ax.text(0.5, 0.5, "polyline N/A", ha="center", va="center",
                    transform=ax.transAxes)
            return
        # 计算合适的 bounding box
        lon_min, lon_max, lat_min, lat_max = bbox_of([q_poly, c_poly], margin=0.004)
        ax.plot(c_poly[:, 0], c_poly[:, 1], color="#4C78A8", lw=1.6, alpha=0.75, label="Candidate")
        ax.plot(q_poly[:, 0], q_poly[:, 1], color="#E45756", lw=2.0, alpha=0.9, label="Query")
        # 起点圆
        ax.scatter(q_poly[0, 0], q_poly[0, 1], color="#E45756", s=55, zorder=6)
        ax.scatter(c_poly[0, 0], c_poly[0, 1], color="#4C78A8", s=55, zorder=6)
        # 终点星
        ax.scatter(q_poly[-1, 0], q_poly[-1, 1], color="#E45756", s=90, marker="*", zorder=7)
        ax.scatter(c_poly[-1, 0], c_poly[-1, 1], color="#4C78A8", s=90, marker="*", zorder=7)
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{label}\nscore={row.combined_score_km:.3f} km", fontsize=9)
        ax.tick_params(labelbottom=False, labelleft=False)
        ax.legend(loc="upper right", fontsize=7)

    for col, row in enumerate(best3.itertuples()):
        _plot_pair(axes[0, col], row, f"Best #{col+1}")
    for col, row in enumerate(worst3.itertuples()):
        _plot_pair(axes[1, col], row, f"Worst #{col+1}")

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] task1 micro → {out}")


# ─────────────────────────────────────────────────────────────────
# 任务 2：异常检测微观特征画像 + 轨迹地图
# ─────────────────────────────────────────────────────────────────

ANOMALY_FEAT_COLS = [
    "max_speed_kmh", "max_segment_km", "speed_std",
    "path_km", "straight_ratio", "curvature",
    "max_turn_rad", "n_zero_steps",
]
ANOMALY_COLORS = {
    "normal":    "#4C78A8",
    "jump":      "#E45756",
    "speeding":  "#F58518",
    "detour":    "#B279A2",
    "truncated": "#54A24B",
}


def task2_micro(cleaned: pd.DataFrame) -> None:
    """
    (A) 特征画像热力图：Top-10 检测异常在各特征上的 Z-score，
        展示是哪些特征让模型「发现」了异常。
    (B) 轨迹地图：Top-10 异常对应的原始轨迹，按异常类型着色标注。
    """
    parquet = os.path.join(TASK2_DIR, "anomaly_dataset.parquet")
    pkl     = os.path.join(TASK2_DIR, "anomaly_dataset.pkl")
    out_feat = os.path.join(TASK2_DIR, "figs", "micro_anomaly_feat.png")
    out_traj = os.path.join(TASK2_DIR, "figs", "micro_anomaly_traj.png")

    # 读数据
    anom = None
    if os.path.exists(parquet):
        try:
            anom = pd.read_parquet(parquet)
        except Exception:
            pass
    if anom is None and os.path.exists(pkl):
        import pickle
        with open(pkl, "rb") as f:
            anom = pickle.load(f)
    if anom is None:
        print("[SKIP] task2 anomaly_dataset 不存在"); return

    poly_idx = load_polyline_index(cleaned)

    # ── (A) 特征热力图 ──────────────────────────────────────
    if not os.path.exists(out_feat):
        # 找出 iforest 得分最高的 10 条（无论真实标签）
        score_col = "score_iforest" if "score_iforest" in anom.columns else None
        if score_col is None:
            print("[SKIP] task2 score_iforest 列不存在，跳过特征热力图")
        else:
            top10 = anom.nlargest(10, score_col).reset_index(drop=True)
            normals = anom[anom["label"] == 0]
            feat_cols = [c for c in ANOMALY_FEAT_COLS if c in anom.columns]

            # Z-score 相对于 normal 分布
            norm_mean = normals[feat_cols].mean()
            norm_std  = normals[feat_cols].std().replace(0, 1)
            z = (top10[feat_cols] - norm_mean) / norm_std   # (10, n_feat)

            fig, ax = plt.subplots(figsize=(len(feat_cols) * 1.3 + 1, 5))
            im = ax.imshow(z.values, cmap="RdBu_r", aspect="auto",
                           vmin=-4, vmax=4)
            ax.set_xticks(range(len(feat_cols)))
            ax.set_xticklabels(feat_cols, rotation=35, ha="right", fontsize=9)
            ax.set_yticks(range(10))
            ylabels = [f"#{i+1} {top10.loc[i,'anomaly_type']} (lbl={int(top10.loc[i,'label'])})"
                       for i in range(10)]
            ax.set_yticklabels(ylabels, fontsize=8)
            # 在格子里写数值
            for r in range(10):
                for c in range(len(feat_cols)):
                    v = z.values[r, c]
                    ax.text(c, r, f"{v:+.1f}", ha="center", va="center",
                            fontsize=7, color="white" if abs(v) > 2 else "black")
            plt.colorbar(im, ax=ax, label="Z-score vs normal baseline")
            ax.set_title("Top-10 detected anomalies — feature Z-score heatmap\n"
                         "(red=extreme high, blue=extreme low relative to normal trips)")
            fig.tight_layout()
            fig.savefig(out_feat)
            plt.close(fig)
            print(f"[OK] task2 micro_feat → {out_feat}")

    # ── (B) 轨迹地图 ──────────────────────────────────────
    if not os.path.exists(out_traj):
        score_col = "score_iforest" if "score_iforest" in anom.columns else None
        top10 = anom.nlargest(10, score_col or anom.columns[0]).reset_index(drop=True) if score_col else anom.head(10).reset_index(drop=True)

        fig, axes = plt.subplots(2, 5, figsize=(18, 7))
        fig.suptitle("Top-10 detected anomalies — original trajectory map\n"
                     "(color = anomaly type label; start=●, end=★)", fontsize=11)
        for i, row in top10.iterrows():
            ax = axes[i // 5, i % 5]
            tid = str(row["TRIP_ID"])
            poly = poly_idx.get(tid)
            atype = str(row.get("anomaly_type", "?"))
            lbl = int(row.get("label", -1))
            color = ANOMALY_COLORS.get(atype, "#999")

            if poly is None or len(poly) < 2:
                ax.text(0.5, 0.5, f"#{i+1}\n{atype}\nno poly",
                        ha="center", va="center", transform=ax.transAxes, fontsize=8)
                ax.set_xticks([]); ax.set_yticks([])
                continue

            lon_min, lon_max, lat_min, lat_max = bbox_of([poly], margin=0.005)
            ax.plot(poly[:, 0], poly[:, 1], color=color, lw=1.6, alpha=0.85)
            ax.scatter(poly[0, 0], poly[0, 1], color="#333", s=40, zorder=5)
            ax.scatter(poly[-1, 0], poly[-1, 1], color=color, s=80, marker="*", zorder=6)
            score_val = float(row[score_col]) if score_col else 0.0
            ax.set_title(
                f"#{i+1} {atype} (lbl={lbl})\n"
                f"score={score_val:.3f}  spd={row.get('max_speed_kmh',0):.0f}km/h",
                fontsize=8,
            )
            ax.set_xlim(lon_min, lon_max)
            ax.set_ylim(lat_min, lat_max)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(labelbottom=False, labelleft=False)

        fig.tight_layout()
        fig.savefig(out_traj)
        plt.close(fig)
        print(f"[OK] task2 micro_traj → {out_traj}")


# ─────────────────────────────────────────────────────────────────
# 任务 3：终点预测微观面板
# ─────────────────────────────────────────────────────────────────

def task3_micro_ratio(
    preds: pd.DataFrame,
    poly_idx: dict,
    ratio: float,
    save_path: str,
) -> None:
    """针对一个前缀比例，画 3×4 网格（最佳 4 / 中等 4 / 最差 4）。"""
    sub = preds[np.isclose(preds["ratio"], ratio)].sort_values("err_km").reset_index(drop=True)
    if len(sub) < 3:
        print(f"[SKIP] prefix={int(ratio*100)}% 样本不足"); return

    n = len(sub)
    mid_s = max(0, n // 2 - 2)
    mid_e = min(n, n // 2 + 2)
    picks = pd.concat([sub.head(4), sub.iloc[mid_s:mid_e], sub.tail(4)])
    picks = picks.drop_duplicates("TRIP_ID").head(12).reset_index(drop=True)

    fig = plt.figure(figsize=(17, 13))
    fig.suptitle(
        f"Endpoint prediction micro-view  (prefix={int(ratio*100)}%)\n"
        "Blue line = prefix (model input) │ Gray dashed = true remaining path\n"
        "★ Green = true endpoint │ ✕ Red = predicted endpoint",
        fontsize=11,
    )
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.15)

    row_labels = ["Best 4", "Median 4", "Worst 4"]
    for panel_i, row_data in enumerate(picks.itertuples()):
        ax = fig.add_subplot(gs[panel_i // 4, panel_i % 4])
        tid = str(row_data.TRIP_ID)
        poly = poly_idx.get(tid)

        if poly is None or len(poly) < 4:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_title(f"err={row_data.err_km:.2f} km", fontsize=8)
            continue

        prefix, suffix = cut_poly(poly, ratio)
        true_end  = np.array([row_data.true_end_lon,  row_data.true_end_lat])
        pred_end  = np.array([row_data.pred_end_lon,  row_data.pred_end_lat])

        # 计算合适的 bounding box（包含 prefix + 两个终点）
        all_pts = np.vstack([prefix, true_end[None], pred_end[None]])
        if len(suffix):
            all_pts = np.vstack([all_pts, suffix])
        lon_min, lon_max, lat_min, lat_max = bbox_of([all_pts], margin=0.003)

        if len(suffix) > 0:
            ax.plot(suffix[:, 0], suffix[:, 1],
                    color="#aaa", lw=1.2, ls="--", alpha=0.6, label="True path")
        ax.plot(prefix[:, 0], prefix[:, 1],
                color="#4C78A8", lw=2.0, alpha=0.9, label="Prefix (input)")
        # 起点
        ax.scatter(prefix[0, 0], prefix[0, 1],
                   color="#333", s=50, zorder=6, marker="o")
        # 真实终点
        ax.scatter(true_end[0], true_end[1],
                   color="#54A24B", s=110, marker="*", zorder=8, label="True end")
        # 预测终点
        ax.scatter(pred_end[0], pred_end[1],
                   color="#E45756", s=90, marker="X", zorder=8, label="Pred end")
        # 连线展示偏差
        ax.plot([true_end[0], pred_end[0]], [true_end[1], pred_end[1]],
                color="#E45756", lw=1.2, ls=":", alpha=0.7)

        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelbottom=False, labelleft=False)

        group = row_labels[panel_i // 4]
        ax.set_title(f"{group} err={row_data.err_km:.2f} km", fontsize=8)

        if panel_i == 0:
            ax.legend(loc="upper right", fontsize=6, markerscale=0.8)

    fig.savefig(save_path)
    plt.close(fig)
    print(f"[OK] task3 micro prefix={int(ratio*100)}% → {save_path}")


def task3_micro(cleaned: pd.DataFrame) -> None:
    csv = os.path.join(TASK3_DIR, "predictions.csv")
    if not os.path.exists(csv):
        print("[SKIP] task3 predictions.csv 不存在"); return

    preds = pd.read_csv(csv)
    poly_idx = load_polyline_index(cleaned)

    for ratio in [0.2, 0.4, 0.6]:
        out = os.path.join(TASK3_DIR, "figs", f"micro_endpoint_p{int(ratio*100)}.png")
        if os.path.exists(out):
            print(f"[SKIP] task3 micro_endpoint_p{int(ratio*100)}.png 已存在")
            continue
        task3_micro_ratio(preds, poly_idx, ratio, out)


# ─────────────────────────────────────────────────────────────────
# 任务 4：时长预估微观样本对比
# ─────────────────────────────────────────────────────────────────

MODEL_COLORS = {
    "BaselineMean":          "#ccc",
    "BaselineMedian":        "#bbb",
    "Ridge":                 "#4C78A8",
    "RandomForest":          "#F58518",
    "HistGradientBoosting":  "#72B7B2",
    "LightGBM":              "#B279A2",
}


def task4_micro() -> None:
    """
    从 all_predictions.csv 里按真实时长分三档（短 / 中 / 长）各选 3 条，
    为每条行程画水平柱状图，展示所有模型与真实值的比较。
    """
    all_csv = os.path.join(TASK4_DIR, "all_predictions.csv")
    single_csv = os.path.join(TASK4_DIR, "predictions.csv")
    out = os.path.join(TASK4_DIR, "figs", "micro_duration.png")

    if os.path.exists(out):
        print("[SKIP] task4 micro_duration.png 已存在"); return

    # 优先读 all_predictions.csv；若不存在则从 predictions.csv 构造单模型版
    if os.path.exists(all_csv):
        df = pd.read_csv(all_csv)
        pred_cols = [c for c in df.columns if c.startswith("pred_")]
        model_names = [c.replace("pred_", "") for c in pred_cols]
    elif os.path.exists(single_csv):
        df = pd.read_csv(single_csv)
        model_names = [df["best_model"].iloc[0]]
        df[f"pred_{model_names[0]}"] = df["pred_sec"]
        pred_cols = [f"pred_{model_names[0]}"]
    else:
        print("[SKIP] task4 predictions 不存在"); return

    # 按时长分桶各选 3 条
    buckets = [
        ("Short  (<5 min)",   df["target_sec"] < 300),
        ("Medium (5-20 min)", (df["target_sec"] >= 300) & (df["target_sec"] < 1200)),
        ("Long   (>20 min)",  df["target_sec"] >= 1200),
    ]

    picks = []
    for label, mask in buckets:
        pool = df[mask]
        if len(pool) == 0:
            continue
        n_pick = min(3, len(pool))
        chosen = pool.sample(n=n_pick, random_state=RANDOM_STATE)
        for _, row in chosen.iterrows():
            picks.append((label, row))

    n_trips = len(picks)
    if n_trips == 0:
        print("[SKIP] task4 没有可用样本"); return

    n_models = len(model_names)
    all_names = ["True"] + model_names
    fig, axes = plt.subplots(n_trips, 1, figsize=(11, 2.8 * n_trips))
    if n_trips == 1:
        axes = [axes]

    fig.suptitle(
        "Duration prediction micro-view — per-trip model comparison\n"
        "Green dashed line = true duration; each bar = one model's prediction",
        fontsize=11,
    )

    for j, (bucket_label, row) in enumerate(picks):
        ax = axes[j]
        true_min = row["target_sec"] / 60.0
        vals_min  = {m: row[f"pred_{m}"] / 60.0 for m in model_names}

        bar_names  = all_names
        bar_values = [true_min] + [vals_min[m] for m in model_names]
        bar_colors = ["#54A24B"] + [MODEL_COLORS.get(m, "#999") for m in model_names]

        bars = ax.barh(bar_names, bar_values, color=bar_colors,
                       alpha=0.82, height=0.55, edgecolor="white")
        ax.axvline(true_min, color="#54A24B", lw=2, ls="--", alpha=0.8)

        # 在每个 bar 右端标注数值和与真实值的偏差
        for bar, name, val in zip(bars, bar_names, bar_values):
            if name == "True":
                ax.text(val + 0.1, bar.get_y() + bar.get_height() / 2,
                        f"{val:.1f} min", va="center", fontsize=8, color="#333")
            else:
                err = val - true_min
                sign = "+" if err >= 0 else ""
                ax.text(val + 0.1, bar.get_y() + bar.get_height() / 2,
                        f"{val:.1f}  ({sign}{err:.1f})", va="center", fontsize=7.5)

        ax.set_xlabel("duration (min)", fontsize=9)
        hour = int(row.get("hour", -1))
        wd   = int(row.get("weekday", -1))
        ax.set_title(
            f"{bucket_label}  | true={true_min:.1f} min  | hour={hour}  weekday={wd}  "
            f"| dist={row.get('prefix_path_km', 0):.2f} km",
            fontsize=9,
        )
        ax.tick_params(labelsize=8)
        # x 轴上限：所有值最大值再加 20%
        xmax = max(bar_values) * 1.25
        ax.set_xlim(0, xmax)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] task4 micro_duration → {out}")


# ─────────────────────────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────────────────────────

def main() -> None:
    ensure_dirs(
        os.path.join(TASK1_DIR, "figs"),
        os.path.join(TASK2_DIR, "figs"),
        os.path.join(TASK3_DIR, "figs"),
        os.path.join(TASK4_DIR, "figs"),
    )

    with timer("加载清洗后数据（含 POLYLINE_ARR）"):
        cleaned = load_cleaned()
        cleaned["TRIP_ID"] = cleaned["TRIP_ID"].astype(str)
        print(f"  cleaned rows: {len(cleaned)}")

    with timer("Task1 micro"):
        task1_micro(cleaned)
    with timer("Task2 micro"):
        task2_micro(cleaned)
    with timer("Task3 micro"):
        task3_micro(cleaned)
    with timer("Task4 micro"):
        task4_micro()

    print("\n[DONE] 所有微观可视化已完成。")
    print("  task1 → output/task1/figs/micro_comparison.png")
    print("  task2 → output/task2/figs/micro_anomaly_feat.png  +  micro_anomaly_traj.png")
    print("  task3 → output/task3/figs/micro_endpoint_p{20,40,60}.png")
    print("  task4 → output/task4/figs/micro_duration.png")


if __name__ == "__main__":
    main()
