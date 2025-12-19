#!/usr/bin/env python3
# plot_eval_summary_3methods.py
# ------------------------------------------------------------
# Plot reviewer-friendly comparisons for THREE methods:
#   - PhysicsKAN (yours)
#   - MLP baseline
#   - KAN baseline
#
# Reads eval_summary.json (single run or multiple runs/seeds).
#
# Usage:
#   python plot_eval_summary_3methods.py \
#     --json results_eval_v54/eval_summary.json \
#     --out plots_reviewer --H 50
#
# Multiple runs:
#   python plot_eval_summary_3methods.py \
#     --json seed0/eval_summary.json seed1/eval_summary.json seed2/eval_summary.json \
#     --out plots_reviewer_multi --H 50
# ------------------------------------------------------------

import argparse
import json
import os
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt


# ---------- Method name normalization (robust to naming variants) ----------
ALIASES = {
    "physic skan": "PhysicsKAN",
    "physicskan": "PhysicsKAN",
    "physics_kan": "PhysicsKAN",
    "physics_kan_v": "PhysicsKAN",
    "physic_kan": "PhysicsKAN",
    "physics": "PhysicsKAN",

    "mlp": "Baseline_MLP",
    "baseline_mlp": "Baseline_MLP",
    "baselinemlp": "Baseline_MLP",
    "baseline-mlp": "Baseline_MLP",

    "kan": "Baseline_KAN",
    "baseline_kan": "Baseline_KAN",
    "baselinekan": "Baseline_KAN",
    "baseline-kan": "Baseline_KAN",
}

DISPLAY = {
    "PhysicsKAN": "PhysicsKAN (yours)",
    "Baseline_MLP": "MLP baseline",
    "Baseline_KAN": "KAN baseline",
}

TARGET_ORDER = ["PhysicsKAN", "Baseline_MLP", "Baseline_KAN"]

ONE_STEP_METRICS = [
    ("traj_mse", "One-step trajectory MSE"),
    ("vel_mse", "One-step velocity MSE"),
    ("pos_mse", "One-step position MSE"),
]

def normalize_name(name: str) -> str:
    s = name.strip().lower().replace("__", "_").replace("-", "_")
    # exact alias keys
    if s in ALIASES:
        return ALIASES[s]
    # soft matching
    if "physics" in s and "kan" in s:
        return "PhysicsKAN"
    if "mlp" in s:
        return "Baseline_MLP"
    if "kan" in s:
        return "Baseline_KAN"
    return name  # fallback

def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)

def mean_std(xs: List[float]) -> Tuple[float, float]:
    if xs is None or len(xs) == 0:
        return np.nan, np.nan
    a = np.asarray(xs, dtype=float)
    return float(a.mean()), float(a.std(ddof=0))

def detect_horizons(multi_h: Dict[str, Any]) -> List[int]:
    Hs = set()
    for md in multi_h.values():
        if not isinstance(md, dict):
            continue
        for k in md.keys():
            if isinstance(k, str) and "@" in k and (k.startswith("pos_l2_mean@") or k.startswith("vel_l2_mean@")):
                try:
                    Hs.add(int(k.split("@")[1]))
                except:
                    pass
    return sorted(Hs)

def gather(json_paths: List[str]) -> Tuple[Dict[str, Dict[str, List[float]]], Dict[str, Dict[int, Dict[str, List[float]]]]]:
    """
    one_step_runs[method][metric] -> list over runs
    rollout_runs[method][H][kind] -> list over runs; kind in {"pos","vel"}
    """
    one_step_runs: Dict[str, Dict[str, List[float]]] = {}
    rollout_runs: Dict[str, Dict[int, Dict[str, List[float]]]] = {}

    for p in json_paths:
        J = load_json(p)
        one_step = J.get("one_step", {})
        multi = J.get("multi_horizon", {})

        # normalize keys
        one_step_norm = {}
        for k, v in one_step.items():
            one_step_norm[normalize_name(k)] = v
        multi_norm = {}
        for k, v in multi.items():
            multi_norm[normalize_name(k)] = v

        Hs = detect_horizons(multi_norm)

        # one-step
        for m, md in one_step_norm.items():
            if not isinstance(md, dict):
                continue
            one_step_runs.setdefault(m, {})
            for metric, _ in ONE_STEP_METRICS + [("imu_acc_mse", "IMU accel MSE")]:
                if metric in md and md[metric] is not None:
                    one_step_runs[m].setdefault(metric, []).append(float(md[metric]))

        # rollout
        for m, md in multi_norm.items():
            if not isinstance(md, dict):
                continue
            rollout_runs.setdefault(m, {})
            for H in Hs:
                rollout_runs[m].setdefault(H, {"pos": [], "vel": []})
                pk = f"pos_l2_mean@{H}"
                vk = f"vel_l2_mean@{H}"
                if pk in md and md[pk] is not None:
                    rollout_runs[m][H]["pos"].append(float(md[pk]))
                if vk in md and md[vk] is not None:
                    rollout_runs[m][H]["vel"].append(float(md[vk]))

    return one_step_runs, rollout_runs

def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

def require_methods_present(one_step_runs, rollout_runs):
    present = set(one_step_runs.keys()) | set(rollout_runs.keys())
    missing = [m for m in TARGET_ORDER if m not in present]
    if missing:
        raise SystemExit(
            f"[ERROR] Missing required method(s) in eval_summary.json: {missing}\n"
            f"Present keys: {sorted(present)}\n"
            f"Tip: check your json keys under 'one_step'/'multi_horizon'."
        )

def plot_one_step(one_step_runs, out_dir: str):
    ensure_dir(out_dir)
    for metric, title in ONE_STEP_METRICS:
        vals, errs, labels = [], [], []
        for m in TARGET_ORDER:
            mu, sd = mean_std(one_step_runs.get(m, {}).get(metric, []))
            vals.append(mu); errs.append(sd); labels.append(DISPLAY[m])

        plt.figure()
        x = np.arange(len(labels))
        plt.bar(x, vals, yerr=errs, capsize=3)
        plt.xticks(x, labels, rotation=12, ha="right")
        plt.yscale("log")
        plt.ylabel(metric)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"one_step_{metric}.png"), dpi=220)
        plt.close()

def plot_rollout(rollout_runs, out_dir: str):
    ensure_dir(out_dir)
    # horizons from any method
    Hs = sorted({H for m in TARGET_ORDER for H in rollout_runs.get(m, {}).keys()})
    if not Hs:
        raise SystemExit("[ERROR] No rollout horizons found in json (expected keys like pos_l2_mean@50).")

    def _plot(kind: str, fname: str, ylab: str, title: str):
        plt.figure()
        for m in TARGET_ORDER:
            ys, yerr = [], []
            for H in Hs:
                mu, sd = mean_std(rollout_runs.get(m, {}).get(H, {}).get(kind, []))
                ys.append(mu); yerr.append(sd)
            plt.errorbar(Hs, ys, yerr=yerr, marker="o", capsize=3, label=DISPLAY[m])
        plt.xlabel("Horizon (steps)")
        plt.ylabel(ylab)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=240)
        plt.close()

    _plot("pos", "rollout_pos_l2.png", "Mean L2 position error", "Rollout position error vs horizon")
    _plot("vel", "rollout_vel_l2.png", "Mean L2 velocity error", "Rollout velocity error vs horizon")

def plot_improvement(rollout_runs, out_dir: str, H: int):
    """
    Two-bar plot: baseline/physics at horizon H (higher is better).
    """
    ensure_dir(out_dir)

    def mu(method: str, kind: str) -> float:
        return mean_std(rollout_runs.get(method, {}).get(H, {}).get(kind, []))[0]

    phys_pos = mu("PhysicsKAN", "pos")
    phys_vel = mu("PhysicsKAN", "vel")
    mlp_pos  = mu("Baseline_MLP", "pos")
    mlp_vel  = mu("Baseline_MLP", "vel")
    kan_pos  = mu("Baseline_KAN", "pos")
    kan_vel  = mu("Baseline_KAN", "vel")

    # factors baseline / physics
    pos_factors = [mlp_pos/phys_pos, kan_pos/phys_pos]
    vel_factors = [mlp_vel/phys_vel, kan_vel/phys_vel]
    labels = ["MLP / PhysicsKAN", "KAN / PhysicsKAN"]

    plt.figure()
    x = np.arange(2)
    plt.bar(x, pos_factors)
    plt.xticks(x, labels, rotation=10, ha="right")
    plt.axhline(1.0, linestyle="--")
    plt.ylabel(f"Improvement factor at H={H} (baseline / PhysicsKAN)")
    plt.title(f"Position improvement at H={H} (higher is better)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"improvement_pos_H{H}.png"), dpi=240)
    plt.close()

    plt.figure()
    plt.bar(x, vel_factors)
    plt.xticks(x, labels, rotation=10, ha="right")
    plt.axhline(1.0, linestyle="--")
    plt.ylabel(f"Improvement factor at H={H} (baseline / PhysicsKAN)")
    plt.title(f"Velocity improvement at H={H} (higher is better)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"improvement_vel_H{H}.png"), dpi=240)
    plt.close()

def print_headlines(one_step_runs, rollout_runs, H: int):
    def mu_one(method: str, metric: str) -> float:
        return mean_std(one_step_runs.get(method, {}).get(metric, []))[0]
    def mu_roll(method: str, kind: str) -> float:
        return mean_std(rollout_runs.get(method, {}).get(H, {}).get(kind, []))[0]

    phys_traj = mu_one("PhysicsKAN", "traj_mse")
    mlp_traj  = mu_one("Baseline_MLP", "traj_mse")
    kan_traj  = mu_one("Baseline_KAN", "traj_mse")

    phys_pos  = mu_roll("PhysicsKAN", "pos")
    mlp_pos   = mu_roll("Baseline_MLP", "pos")
    kan_pos   = mu_roll("Baseline_KAN", "pos")

    phys_vel  = mu_roll("PhysicsKAN", "vel")
    mlp_vel   = mu_roll("Baseline_MLP", "vel")
    kan_vel   = mu_roll("Baseline_KAN", "vel")

    print("\n=== Headline numbers (copy/paste) ===")
    print(f"One-step traj_mse: PhysicsKAN {phys_traj:.6g} | MLP {mlp_traj:.6g} | KAN {kan_traj:.6g}")
    print(f"Rollout pos_l2@{H}: PhysicsKAN {phys_pos:.6g} | MLP {mlp_pos:.6g} | KAN {kan_pos:.6g}")
    print(f"Rollout vel_l2@{H}: PhysicsKAN {phys_vel:.6g} | MLP {mlp_vel:.6g} | KAN {kan_vel:.6g}")

    if np.isfinite(phys_pos) and phys_pos > 0:
        print(f"Position improvement @H={H}:  MLP/Phys {mlp_pos/phys_pos:.2f}× , KAN/Phys {kan_pos/phys_pos:.2f}×")
    if np.isfinite(phys_vel) and phys_vel > 0:
        print(f"Velocity improvement @H={H}:  MLP/Phys {mlp_vel/phys_vel:.2f}× , KAN/Phys {kan_vel/phys_vel:.2f}×")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", nargs="+", required=True, help="Path(s) to eval_summary.json")
    ap.add_argument("--out", type=str, default="plots_reviewer", help="Output directory")
    ap.add_argument("--H", type=int, default=50, help="Horizon for improvement plots")
    args = ap.parse_args()

    out_dir = args.out
    ensure_dir(out_dir)

    one_step_runs, rollout_runs = gather(args.json)

    # Ensure the three methods exist (otherwise fail fast with helpful message)
    require_methods_present(one_step_runs, rollout_runs)

    plot_one_step(one_step_runs, out_dir)
    plot_rollout(rollout_runs, out_dir)
    plot_improvement(rollout_runs, out_dir, H=args.H)
    print_headlines(one_step_runs, rollout_runs, H=args.H)

    print(f"\nSaved figures to: {os.path.abspath(out_dir)}")
    print("Generated:")
    for metric, _ in ONE_STEP_METRICS:
        print(f"  - one_step_{metric}.png")
    print("  - rollout_pos_l2.png")
    print("  - rollout_vel_l2.png")
    print(f"  - improvement_pos_H{args.H}.png")
    print(f"  - improvement_vel_H{args.H}.png")

if __name__ == "__main__":
    main()
