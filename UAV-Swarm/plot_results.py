import os
import numpy as np
import matplotlib.pyplot as plt


def load(path):
    return np.load(path) if os.path.exists(path) else None


def main():
    curves = [
        ("Baseline MLP", load("results/loss_baseline_mlp.npy")),
        ("Baseline KAN", load("results/loss_basic_kan.npy")),
        ("Physics-KAN (RH target + turn)", load("results/loss_physics_kan_rh_b3_v2.npy")),
    ]

    plt.figure(figsize=(7, 4))
    for name, y in curves:
        if y is None:
            print("Missing:", name)
            continue
        plt.plot(y, label=name)

    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Trajectory Loss (log)")
    plt.title("Training Loss Comparison")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.legend()

    os.makedirs("results", exist_ok=True)
    out = "results/loss_comparison.png"
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    print("Saved:", out)
    plt.show()


if __name__ == "__main__":
    main()
