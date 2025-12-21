import argparse

import numpy as np

import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--physick", type=str, required=True, help="path to rollout_vel_mse.npy for PhysicK")

    ap.add_argument("--mlp", type=str, required=True, help="path to rollout_vel_mse.npy for MLP")

    ap.add_argument("--kan", type=str, required=True, help="path to rollout_vel_mse.npy for KAN")

    ap.add_argument("--out", type=str, default="boids_rollout_velmse.png")

    args = ap.parse_args()

    vel_p = np.load(args.physick)

    vel_m = np.load(args.mlp)

    vel_k = np.load(args.kan)

    H = min(len(vel_p)-1, len(vel_m)-1, len(vel_k)-1)

    x = np.arange(1, H + 1)

    plt.figure(figsize=(6.6, 5.2), dpi=150)

    plt.plot(x, vel_p[:H], label="PhysiCK (physick)")

    plt.plot(x, vel_m[:H], label="MLP")

    plt.plot(x, vel_k[:H], label="KAN")

    plt.xlabel("Rollout horizon")

    plt.ylabel("Velocity MSE")
    plt.yscale("log")

    plt.title("Boids rollout velocity MSE")

    plt.legend()

    plt.tight_layout()

    plt.savefig(args.out)

    print("[plot] saved:", args.out)


if __name__ == "__main__":
    main()



