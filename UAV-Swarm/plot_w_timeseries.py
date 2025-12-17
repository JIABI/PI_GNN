import argparse
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from dataset import get_dataloader
from vision import DinoVisionEncoder
from physics_kan import DroneWorldModel


def safe_unit(x, eps=1e-6):
    return x / (torch.norm(x, dim=-1, keepdim=True) + eps)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="results")
    p.add_argument("--max_steps", type=int, default=4000)
    p.add_argument("--horizon_k", type=int, default=10)
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location=device)
    vision = DinoVisionEncoder(z_dim=2).to(device)
    world = DroneWorldModel(z_dim=2).to(device)
    vision.load_state_dict(ckpt["vision"], strict=True)
    world.load_state_dict(ckpt["world"], strict=True)
    vision.eval()
    world.eval()

    loader = get_dataloader(
        batch_size=1, shuffle=False, num_workers=0,
        return_context=True, horizon_k=args.horizon_k
    )

    # time series buffers
    w_pred_all = []
    d_tgt_all = []
    vnorm_all = []

    uT_all = []
    alat_norm_all = []

    aphy_norm_all = []
    ares_norm_all = []
    apred_norm_all = []

    step = 0
    for batch in loader:
        # physics mode: 8 items
        imgs, x, v, x_next, v_next, dt, x_tgt, b3 = batch

        imgs = imgs.to(device)
        x = x.to(device)
        v = v.to(device)
        x_tgt = x_tgt.to(device)
        b3 = b3.to(device)

        z = vision(imgs)
        a_pred, w_pred, a_res, a_phy = world(x.unsqueeze(1), v.unsqueeze(1), z, x_tgt, b3)

        # shapes: [1,1,3], [1,1,5]
        a_pred0 = a_pred.squeeze(0).squeeze(0)   # [3]
        a_res0  = a_res.squeeze(0).squeeze(0)    # [3]
        a_phy0  = a_phy.squeeze(0).squeeze(0)    # [3]
        w0      = w_pred.squeeze(0).squeeze(0)   # [5]

        # context scalars
        d_tgt = torch.norm((x_tgt - x), dim=-1).item()
        vnorm = torch.norm(v, dim=-1).item()

        # controller decomposition using b3
        b3_dir = safe_unit(b3).squeeze(0)        # [3]
        uT = torch.dot(a_res0, b3_dir).item()    # scalar along thrust direction
        a_lat = a_res0 - (uT * b3_dir)
        alat_norm = torch.norm(a_lat).item()

        # norms
        aphy_norm = torch.norm(a_phy0).item()
        ares_norm = torch.norm(a_res0).item()
        apred_norm = torch.norm(a_pred0).item()

        # append
        w_pred_all.append(w0.detach().cpu().numpy())
        d_tgt_all.append(d_tgt)
        vnorm_all.append(vnorm)

        uT_all.append(uT)
        alat_norm_all.append(alat_norm)

        aphy_norm_all.append(aphy_norm)
        ares_norm_all.append(ares_norm)
        apred_norm_all.append(apred_norm)

        step += 1
        if step >= args.max_steps:
            break

    # to numpy
    w_pred_all = np.asarray(w_pred_all)          # [T,5]
    d_tgt_all = np.asarray(d_tgt_all)            # [T]
    vnorm_all = np.asarray(vnorm_all)            # [T]
    uT_all = np.asarray(uT_all)                  # [T]
    alat_norm_all = np.asarray(alat_norm_all)    # [T]
    aphy_norm_all = np.asarray(aphy_norm_all)    # [T]
    ares_norm_all = np.asarray(ares_norm_all)    # [T]
    apred_norm_all = np.asarray(apred_norm_all)  # [T]

    os.makedirs(args.out_dir, exist_ok=True)

    # save arrays
    np.save(os.path.join(args.out_dir, "w_pred_timeseries.npy"), w_pred_all)
    np.save(os.path.join(args.out_dir, "d_tgt_timeseries.npy"), d_tgt_all)
    np.save(os.path.join(args.out_dir, "vnorm_timeseries.npy"), vnorm_all)
    np.save(os.path.join(args.out_dir, "uT_timeseries.npy"), uT_all)
    np.save(os.path.join(args.out_dir, "alat_norm_timeseries.npy"), alat_norm_all)
    np.save(os.path.join(args.out_dir, "aphy_norm_timeseries.npy"), aphy_norm_all)
    np.save(os.path.join(args.out_dir, "ares_norm_timeseries.npy"), ares_norm_all)
    np.save(os.path.join(args.out_dir, "apred_norm_timeseries.npy"), apred_norm_all)

    t = np.arange(len(d_tgt_all))

    # -------- Plot 1: distance to target --------
    plt.figure(figsize=(10, 3))
    plt.plot(t, d_tgt_all)
    plt.title("Distance to Receding-Horizon Target (Time Series)")
    plt.xlabel("Step")
    plt.ylabel("||x_tgt - x||")
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "distance_to_target_timeseries.png"), dpi=200)
    if args.show:
        plt.show()
    plt.close()

    # -------- Plot 2: speed --------
    plt.figure(figsize=(10, 3))
    plt.plot(t, vnorm_all)
    plt.title("Speed ||v|| (Time Series)")
    plt.xlabel("Step")
    plt.ylabel("||v||")
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "speed_timeseries.png"), dpi=200)
    if args.show:
        plt.show()
    plt.close()

    # -------- Plot 3: physics weights --------
    names = ["w0_repulse", "w1_attract", "w2_drag", "w3_ground", "w4_turn"]
    plt.figure(figsize=(12, 8))
    for i in range(5):
        ax = plt.subplot(3, 2, i + 1)
        ax.plot(t, w_pred_all[:, i])
        ax.set_title(names[i])
        ax.set_xlabel("Step")
        ax.set_ylabel("Weight")
        ax.grid(True, linestyle="--", linewidth=0.5)

    ax = plt.subplot(3, 2, 6)
    ax.plot(t, d_tgt_all, label="d_tgt")
    ax.plot(t, vnorm_all, label="||v||")
    ax.set_title("Context signals")
    ax.set_xlabel("Step")
    ax.grid(True, linestyle="--", linewidth=0.5)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "w_timeseries.png"), dpi=200)
    if args.show:
        plt.show()
    plt.close()

    # -------- Plot 4: controller decomposition --------
    plt.figure(figsize=(12, 6))
    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(t, uT_all)
    ax1.set_title("Residual thrust scalar u_T(t)  (≈ a_res · b3)")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("u_T")
    ax1.grid(True, linestyle="--", linewidth=0.5)

    ax2 = plt.subplot(2, 1, 2)
    ax2.plot(t, alat_norm_all)
    ax2.set_title("Residual lateral magnitude ||a_perp||(t)")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("||a_perp||")
    ax2.grid(True, linestyle="--", linewidth=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "controller_decomposition_timeseries.png"), dpi=200)
    if args.show:
        plt.show()
    plt.close()

    # -------- Plot 5: norm budget (phy vs res vs total) --------
    plt.figure(figsize=(12, 4))
    plt.plot(t, aphy_norm_all, label="||a_phy||")
    plt.plot(t, ares_norm_all, label="||a_res||")
    plt.plot(t, apred_norm_all, label="||a_pred||")
    plt.title("Acceleration Norm Budget (Physics vs Residual vs Total)")
    plt.xlabel("Step")
    plt.ylabel("Norm")
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "acc_norm_budget_timeseries.png"), dpi=200)
    if args.show:
        plt.show()
    plt.close()

    print("Saved plots + arrays to:", args.out_dir)


if __name__ == "__main__":
    main()
