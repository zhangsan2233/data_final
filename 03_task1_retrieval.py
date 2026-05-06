"""任务 1：两阶段轨迹检索。

设计思路：
- 候选库: 从清洗样本里再抽一个 N_CANDIDATES (默认 30000) 的子集；
- 查询集: 从候选库外随机选 N_QUERIES (默认 100) 条；
- 每条轨迹做等长重采样到 32 个点，得到形状 (32, 2) 的轨迹张量；
- 第一阶段（粗排）：用 4 维粗特征 [start_lon, start_lat, end_lon, end_lat]
  在球面距离意义下做 KDTree（haversine 近似为欧氏更便利，先做经纬度近邻）；
- 第二阶段（精排）：在每个查询的 Top-K1 (默认 200) 候选里用 Hausdorff 距离做精细排序，
  另外比较一种「重采样欧氏序列差均值」(point-wise mean distance) 做对照。

输出：
- output/task1/retrieval_results.csv          每条查询的 Top-10 ID + 距离
- output/task1/retrieval_evaluation.txt       检索效果指标 + 案例分析
- output/task1/figs/query_*.png               查询轨迹与 Top-5 候选的叠加图
"""

from __future__ import annotations

import json
import os
import sys
from io import StringIO
from typing import Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.neighbors import BallTree

from utils import (
    EARTH_RADIUS_KM,
    PORTO_BBOX,
    RANDOM_STATE,
    TASK1_DIR,
    ensure_dirs,
    haversine_km,
    hausdorff_km,
    load_cleaned,
    resample_polyline,
    setup_matplotlib,
    timer,
)

setup_matplotlib()


N_CANDIDATES = 30_000
N_QUERIES = 100
RESAMPLE_K = 32
TOPK_COARSE = 200      # 第一阶段保留的候选数
TOPK_FINE = 10         # 第二阶段输出的最终 Top-K
N_VIS = 12             # 可视化前若干条查询


def to_array(seq) -> np.ndarray:
    """把已经由 load_cleaned() 归一化过的 POLYLINE_ARR 元素转成 ndarray。

    load_cleaned() 调用了 utils._norm_poly，保证每个元素都是 (N, 2) float32 或
    空数组 (0, 2)。这里只做简单的类型断言，不再重复解析。
    """
    if isinstance(seq, np.ndarray):
        return seq.astype(np.float32, copy=False)
    # 兜底：仍然调用 utils 的归一化函数
    from utils import _norm_poly
    return _norm_poly(seq)


def build_resampled_matrix(polylines: list, k: int) -> np.ndarray:
    """把所有轨迹 resample 到长度 k，堆叠成 (n, k, 2) 矩阵。"""
    n = len(polylines)
    out = np.zeros((n, k, 2), dtype=np.float32)
    for i, p in enumerate(polylines):
        out[i] = resample_polyline(to_array(p), k)
    return out


def pointwise_mean_km(query_pts: np.ndarray, cand_pts: np.ndarray) -> np.ndarray:
    """逐点 haversine 均值距离。query_pts: (k, 2), cand_pts: (m, k, 2) -> (m,)。"""
    qlon = query_pts[:, 0]
    qlat = query_pts[:, 1]
    clon = cand_pts[:, :, 0]
    clat = cand_pts[:, :, 1]
    d = haversine_km(qlon, qlat, clon, clat)  # (m, k)
    return d.mean(axis=1)


def main() -> None:
    ensure_dirs(TASK1_DIR, os.path.join(TASK1_DIR, "figs"))
    final_csv = os.path.join(TASK1_DIR, "retrieval_results.csv")
    eval_txt = os.path.join(TASK1_DIR, "retrieval_evaluation.txt")
    if os.path.exists(final_csv) and os.path.exists(eval_txt):
        print("[SKIP] 任务 1 已生成结果。")
        return

    df = load_cleaned()
    rng = np.random.default_rng(RANDOM_STATE)

    df = df.dropna(subset=["start_lon", "start_lat", "end_lon", "end_lat"]).reset_index(drop=True)
    # load_cleaned() 已经在 POLYLINE_ARR 上跑过 _norm_poly，直接过滤空轨迹即可
    n_before = len(df)
    df = df[df["POLYLINE_ARR"].map(len) >= 2].reset_index(drop=True)
    n_bad = n_before - len(df)
    if n_bad > 0:
        print(f"[WARN] 过滤掉 {n_bad} 条空/短轨迹")

    n_total = min(len(df), N_CANDIDATES + N_QUERIES * 2)
    df = df.sample(n=n_total, random_state=RANDOM_STATE).reset_index(drop=True)
    if len(df) <= N_QUERIES:
        raise RuntimeError("可用轨迹数量不足，无法构建查询集。")

    query_idx = rng.choice(len(df), size=N_QUERIES, replace=False)
    cand_mask = np.ones(len(df), dtype=bool)
    cand_mask[query_idx] = False
    cand_idx = np.where(cand_mask)[0]
    if len(cand_idx) > N_CANDIDATES:
        cand_idx = rng.choice(cand_idx, size=N_CANDIDATES, replace=False)

    cand_df = df.iloc[cand_idx].reset_index(drop=True)
    query_df = df.iloc[query_idx].reset_index(drop=True)

    # 第一阶段使用 4 维粗特征
    coarse_feat_cand = cand_df[[
        "start_lon", "start_lat", "end_lon", "end_lat",
    ]].to_numpy(dtype=np.float32)
    coarse_feat_query = query_df[[
        "start_lon", "start_lat", "end_lon", "end_lat",
    ]].to_numpy(dtype=np.float32)

    with timer("Stage1: 构建 KDTree 并粗排"):
        # BallTree(metric=euclidean) 在小范围经纬度内近似可用，速度极快
        tree = BallTree(coarse_feat_cand, metric="euclidean")
        # 取得每个查询的前 TOPK_COARSE 候选
        dist_coarse, ind_coarse = tree.query(coarse_feat_query, k=TOPK_COARSE)

    with timer("Stage2: 重采样轨迹 + 精排"):
        cand_resamp = build_resampled_matrix(cand_df["POLYLINE_ARR"].tolist(), RESAMPLE_K)
        query_resamp = build_resampled_matrix(query_df["POLYLINE_ARR"].tolist(), RESAMPLE_K)

        records = []
        viz_records = []
        for qi in range(len(query_df)):
            cand_ids = ind_coarse[qi]
            cand_pts = cand_resamp[cand_ids]
            qpts = query_resamp[qi]
            mean_d = pointwise_mean_km(qpts, cand_pts)
            # 用 Hausdorff 做更严格的精排（对最大偏离敏感）
            haus = np.array([hausdorff_km(qpts, cand_pts[j]) for j in range(len(cand_ids))], dtype=np.float32)
            # 综合分: 0.5*mean + 0.5*haus
            score = 0.5 * mean_d + 0.5 * haus
            order = np.argsort(score)
            top = order[:TOPK_FINE]
            for rank, j in enumerate(top, 1):
                cid = cand_ids[j]
                records.append({
                    "query_idx": qi,
                    "query_trip_id": query_df.loc[qi, "TRIP_ID"],
                    "rank": rank,
                    "cand_trip_id": cand_df.loc[cid, "TRIP_ID"],
                    "coarse_dist": float(dist_coarse[qi, j]),
                    "pointwise_mean_km": float(mean_d[j]),
                    "hausdorff_km": float(haus[j]),
                    "combined_score_km": float(score[j]),
                    "cand_path_km": float(cand_df.loc[cid, "path_km"]),
                    "cand_duration_sec": float(cand_df.loc[cid, "duration_sec"]),
                })
            if qi < N_VIS:
                viz_records.append({
                    "qi": qi,
                    "qpts": qpts,
                    "cand_top": cand_resamp[cand_ids[top[:5]]],
                    "trip_id": query_df.loc[qi, "TRIP_ID"],
                    "topk_scores": score[top[:5]],
                })

    out = pd.DataFrame.from_records(records)
    out.to_csv(final_csv, index=False, encoding="utf-8")
    print(f"[OK] 写出 Top-{TOPK_FINE} 检索结果: {final_csv}")

    with timer("出可视化图"):
        for r in viz_records:
            qi = r["qi"]
            qpts = r["qpts"]
            cand_top = r["cand_top"]
            scores = r["topk_scores"]
            # 固定 4:3 长方形画布
            fig, ax = plt.subplots(figsize=(8, 6))
            for i in range(cand_top.shape[0]):
                ax.plot(
                    cand_top[i, :, 0], cand_top[i, :, 1],
                    color="#999", alpha=0.55, lw=1.2,
                    label=f"Top{i+1} score={scores[i]:.2f} km" if i < 5 else None,
                )
            ax.plot(qpts[:, 0], qpts[:, 1], color="#E45756", lw=2.4, label="Query")
            ax.scatter([qpts[0, 0]], [qpts[0, 1]], color="#54A24B", s=70, zorder=5, label="Query start")
            ax.scatter([qpts[-1, 0]], [qpts[-1, 1]], color="#000", s=70, marker="X", zorder=5, label="Query end")
            # 按当前 query + top 候选轨迹自适应缩放，避免固定全城范围导致轨迹过小
            all_pts = np.concatenate([qpts[None, :, :], cand_top], axis=0).reshape(-1, 2)
            lon_min, lat_min = all_pts.min(axis=0)
            lon_max, lat_max = all_pts.max(axis=0)
            lon_span = lon_max - lon_min
            lat_span = lat_max - lat_min
            # 保底跨度，防止几乎重合时画面过度放大
            min_span = 0.003
            lon_span = max(lon_span, min_span)
            lat_span = max(lat_span, min_span)
            # 给一点边距，让轨迹不贴边
            lon_pad = 0.10 * lon_span
            lat_pad = 0.10 * lat_span
            ax.set_xlim(lon_min - lon_pad, lon_min + lon_span + lon_pad)
            ax.set_ylim(lat_min - lat_pad, lat_min + lat_span + lat_pad)
            ax.set_title(f"Query {qi} - {r['trip_id']}")
            # 保持经纬度单位等比例，避免轨迹形状被拉伸
            ax.set_aspect("equal", adjustable="datalim")
            # 自适应主刻度数量，提升可读性
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.legend(loc="upper right", fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(TASK1_DIR, "figs", f"query_{qi:02d}.png"))
            plt.close(fig)

    write_eval(out, query_df, cand_df, eval_txt)


def write_eval(results: pd.DataFrame, query_df: pd.DataFrame, cand_df: pd.DataFrame, path: str) -> None:
    buf = StringIO()
    w = lambda s="": buf.write(str(s) + "\n")
    w("=" * 70)
    w("任务 1 - 轨迹检索效果评估")
    w("=" * 70)
    w(f"查询数: {len(query_df)}, 候选库: {len(cand_df)}, 重采样长度: {RESAMPLE_K}")
    w(f"两阶段配置: Stage1 KDTree 取 Top-{TOPK_COARSE}; Stage2 综合 Hausdorff + Pointwise mean，最终 Top-{TOPK_FINE}")
    w()

    # Top1/Top5/Top10 平均距离
    for k in (1, 5, 10):
        sub = results[results["rank"] <= k]
        agg = sub.groupby("query_idx")["combined_score_km"].mean()
        w(f"平均 Top-{k} 综合距离 (km): mean={agg.mean():.3f}  median={agg.median():.3f}  p95={agg.quantile(0.95):.3f}")
    w()

    # 起点/终点对齐误差（简易代理指标）
    join = results.merge(
        cand_df[["TRIP_ID", "start_lon", "start_lat", "end_lon", "end_lat"]],
        left_on="cand_trip_id", right_on="TRIP_ID", how="left"
    )
    join = join.merge(
        query_df[["TRIP_ID", "start_lon", "start_lat", "end_lon", "end_lat"]].rename(
            columns={"start_lon": "q_slon", "start_lat": "q_slat", "end_lon": "q_elon", "end_lat": "q_elat"}
        ),
        left_on="query_trip_id", right_on="TRIP_ID", how="left", suffixes=("", "_q")
    )
    join["start_err_km"] = haversine_km(join["start_lon"], join["start_lat"], join["q_slon"], join["q_slat"])
    join["end_err_km"] = haversine_km(join["end_lon"], join["end_lat"], join["q_elon"], join["q_elat"])
    for k in (1, 5, 10):
        sub = join[join["rank"] <= k]
        w(f"Top-{k} 起点误差均值 = {sub['start_err_km'].mean():.3f} km, "
          f"终点误差均值 = {sub['end_err_km'].mean():.3f} km")
    w()

    # 案例：列出 5 条最佳与 5 条最差查询，便于报告分析
    by_q = results[results["rank"] == 1].sort_values("combined_score_km")
    w("案例: Top-1 最相似 5 条查询")
    w(by_q.head(5)[["query_trip_id", "cand_trip_id", "combined_score_km", "hausdorff_km", "pointwise_mean_km"]].to_string(index=False))
    w()
    w("案例: Top-1 最差 5 条查询 (相似度分最大)")
    w(by_q.tail(5)[["query_trip_id", "cand_trip_id", "combined_score_km", "hausdorff_km", "pointwise_mean_km"]].to_string(index=False))
    w()
    w("[案例分析提示] 在写报告时:")
    w("  - 「看起来正确」: 起点/终点都接近、形状重叠度高的；")
    w("  - 「相似度高但不直观」: 起终点接近但路径中段偏离较远(如绕行)的；")
    w("  - 可结合 figs/query_*.png 选若干代表案例点评。")

    with open(path, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())


if __name__ == "__main__":
    main()
