import os, json

import numpy as np

import matplotlib.pyplot as plt


def load_curve(path):
    with open(path, "r") as f:
        j = json.load(f)

    return np.array(j["pos_mse_curve"]), np.array(j["vel_mse_curve"]), j


def main():
    import argparse

    ap = argparse.ArgumentParser()

    ap.add_argument("--physick", type=str, required=True)

    ap.add_argument("--mlp", type=str, required=True)

    ap.add_argument("--kan", type=str, required=True)

    ap.add_argument("--out", type=str, default="out/plots/boids_rollout.png")

    args = ap.parse_args()

    p1, v1, j1 = load_curve(args.physick)

    p2, v2, j2 = load_curve(args.mlp)

    p3, v3, j3 = load_curve(args.kan)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    plt.figure()

    plt.plot(np.arange(1, len(p1) + 1), p1, label="PhysiCK (physick)")

    plt.plot(np.arange(1, len(p2) + 1), p2, label="MLP")

    plt.plot(np.arange(1, len(p3) + 1), p3, label="KAN")

    plt.xlabel("Rollout horizon")

    plt.ylabel("Position MSE")

    plt.legend()

    plt.tight_layout()

    plt.savefig(args.out, dpi=200)

    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()

