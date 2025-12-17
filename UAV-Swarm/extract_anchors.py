import torch

import torch.nn as nn
import argparse
import os
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans


def load_groundtruth(gt_path: str):
    df = pd.read_csv(gt_path, sep=r"\s+", header=None, comment="#")
    df = df.iloc[:, :8]
    df.columns = ["timestamp", "tx", "ty", "tz", "qx", "qy", "qz", "qw"]
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    t = df["timestamp"].values.astype(np.float64)
    x = df[["tx", "ty", "tz"]].values.astype(np.float64)
    return t, x


def compute_motion_scores(t: np.ndarray, x: np.ndarray):
    # dt
    dt = np.diff(t)
    dt = np.maximum(dt, 1e-6)

    # v
    dx = np.diff(x, axis=0)
    v = dx / dt[:, None]
    v = np.vstack([v[0], v])

    # a (finite difference)
    dv = np.diff(v, axis=0)
    a = dv / dt[:, None]
    a = np.vstack([a[0], a])

    speed = np.linalg.norm(v, axis=1)
    acc = np.linalg.norm(a, axis=1)

    # curvature proxy: ||v x a|| / ||v||^3 (stable proxy)
    cross = np.linalg.norm(np.cross(v, a), axis=1)
    curv = cross / (np.maximum(speed, 1e-3) ** 3)

    # combined score emphasizes "events"
    score = acc + 0.5 * (curv / (np.median(curv) + 1e-9))
    return v, a, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out", type=str, default="data/anchors.npy")
    parser.add_argument("--k", type=int, default=12, help="Number of anchors to extract")
    parser.add_argument("--top_frac", type=float, default=0.25, help="Use top fraction of event points")
    args = parser.parse_args()

    gt_path = os.path.join(args.data_dir, "groundtruth.txt")
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"Missing {gt_path}")

    t, x = load_groundtruth(gt_path)
    v, a, score = compute_motion_scores(t, x)

    # select event points (top fraction)
    n = len(score)
    top_n = max(args.k * 20, int(n * args.top_frac))
    idx = np.argsort(score)[-top_n:]
    pts = x[idx]

    # KMeans anchors
    km = KMeans(n_clusters=args.k, random_state=0, n_init="auto")
    labels = km.fit_predict(pts)
    centers = km.cluster_centers_  # [K,3]

    # order anchors by time: for each cluster, compute mean timestamp of its points
    mean_t = np.zeros(args.k, dtype=np.float64)
    for k in range(args.k):
        cluster_pts_idx = idx[labels == k]
        mean_t[k] = np.mean(t[cluster_pts_idx]) if len(cluster_pts_idx) > 0 else np.inf

    order = np.argsort(mean_t)
    centers_ordered = centers[order]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.save(args.out, centers_ordered.astype(np.float32))
    print(f"[anchors] Saved {args.k} anchors to {args.out}")
    print("[anchors] Ordered centers (first 3):")
    print(centers_ordered[:3])


if __name__ == "__main__":
    main()
