import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_dataloader
from vision import DinoVisionEncoder
from physics_kan import DroneWorldModel
from solver import InnerLoopSolver


def _unpack_batch(batch, device):
    """
    dataset outputs:
      - 10: (img, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H)
      - 12: (img, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H, a_imu_w, w_imu_b)
    """
    if len(batch) == 10:
        imgs, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H = batch
        a_imu_w = torch.zeros_like(x)
        w_imu_b = torch.zeros_like(x)
    elif len(batch) == 12:
        imgs, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H, a_imu_w, w_imu_b = batch
    else:
        raise ValueError(f"Unexpected batch length={len(batch)} (expect 10/12)")

    imgs = imgs.to(device, non_blocking=True)
    x = x.to(device, non_blocking=True)
    v = v.to(device, non_blocking=True)
    x_next = x_next.to(device, non_blocking=True)
    v_next = v_next.to(device, non_blocking=True)
    dt = dt.to(device, non_blocking=True)
    x_tgt = x_tgt.to(device, non_blocking=True)
    b3 = b3.to(device, non_blocking=True)
    x_H = x_H.to(device, non_blocking=True)
    v_H = v_H.to(device, non_blocking=True)
    a_imu_w = a_imu_w.to(device, non_blocking=True)
    w_imu_b = w_imu_b.to(device, non_blocking=True)

    return imgs, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H, a_imu_w, w_imu_b


@torch.no_grad()
def estimate_kernel_scales_from_loader(
    loader,
    device,
    max_batches=200,
    q=0.70,
    verbose=True,
):
    """
    Estimate d0/v0 from training distribution:
      d_tgt = ||x_tgt - x||, speed = ||v||
    We compute quantiles on a subset of batches for efficiency.
    """
    d_vals = []
    v_vals = []

    n_batches = 0
    for batch in loader:
        _, x, v, _, _, _, x_tgt, _, _, _, _, _ = _unpack_batch(batch, device)

        # x: [B,3], v: [B,3], x_tgt: [B,3]
        d = torch.linalg.norm(x_tgt - x, dim=-1)  # [B]
        s = torch.linalg.norm(v, dim=-1)          # [B]

        d_vals.append(d.detach().float().cpu())
        v_vals.append(s.detach().float().cpu())

        n_batches += 1
        if n_batches >= int(max_batches):
            break

    if len(d_vals) == 0:
        raise RuntimeError("Kernel scale estimation failed: no batches collected.")

    d_all = torch.cat(d_vals, dim=0)
    v_all = torch.cat(v_vals, dim=0)

    d0 = float(torch.quantile(d_all, q).item())
    v0 = float(torch.quantile(v_all, q).item())

    stats = {
        "q": float(q),
        "batches": int(n_batches),
        "d0": d0,
        "v0": v0,
        "d_med": float(torch.median(d_all).item()),
        "v_med": float(torch.median(v_all).item()),
        "d_p90": float(torch.quantile(d_all, 0.90).item()),
        "v_p90": float(torch.quantile(v_all, 0.90).item()),
    }

    if verbose:
        print("[kernel-scale] estimated:", stats)

    return stats


def main():
    p = argparse.ArgumentParser()

    # Train hyperparams
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)

    # Data
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--image_side", type=str, default="left")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--return_imu", action="store_true")

    # Horizon / rollout
    p.add_argument("--horizon_k", type=int, default=10)
    p.add_argument("--rollout_steps", type=int, default=5)
    p.add_argument("--lambda_roll", type=float, default=0.2)
    p.add_argument("--roll_warmup_epochs", type=int, default=5)

    # Loss weights
    p.add_argument("--lambda_acc", type=float, default=0.3)
    p.add_argument("--lambda_vel", type=float, default=10.0)
    p.add_argument("--lambda_imu", type=float, default=0.05)
    p.add_argument("--lambda_res", type=float, default=5e-3)
    p.add_argument("--lambda_ctrl", type=float, default=2e-4)
    p.add_argument("--lambda_data", type=float, default=1e-4)

    # IMU warmup (stabilizes early training)
    p.add_argument("--imu_warmup_epochs", type=int, default=3)

    # Optional teacher
    p.add_argument("--use_phy_teacher", action="store_true")
    p.add_argument("--phy_warmup_epochs", type=int, default=0)
    p.add_argument("--lambda_phy", type=float, default=1.0)

    # World model constraints
    p.add_argument("--res_max", type=float, default=0.5)
    p.add_argument("--thrust_max", type=float, default=25.0)  # safer default
    p.add_argument("--lat_max", type=float, default=15.0)     # safer default
    p.add_argument("--disable_lateral", action="store_true")

    # Kernel scale calibration (Step C)
    p.add_argument("--auto_kernel_scales", action="store_true",
                   help="Estimate d0/v0 from data and set kernel scales before training.")
    p.add_argument("--kernel_q", type=float, default=0.70,
                   help="Quantile for d0/v0 estimation (e.g., 0.70).")
    p.add_argument("--kernel_max_batches", type=int, default=200,
                   help="How many batches to scan for kernel scale estimation.")
    p.add_argument("--kernel_d_clip", type=float, default=6.0,
                   help="Distance clip multiplier in normalized space (larger -> less saturation).")
    p.add_argument("--kernel_v_clip", type=float, default=6.0,
                   help="Speed clip multiplier in normalized space (larger -> less saturation).")

    # I/O
    p.add_argument("--save_dir", type=str, default="checkpoints")
    p.add_argument("--save_name", type=str, default="physics_kan_v54.pt")
    p.add_argument("--results_dir", type=str, default="results")

    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] Device:", device)

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, args.save_name)

    vision = DinoVisionEncoder(z_dim=2).to(device)

    world = DroneWorldModel(
        z_dim=2,
        res_max=args.res_max,
        thrust_max=args.thrust_max,
        lat_max=args.lat_max,
        enable_lateral=(not args.disable_lateral),
    ).to(device)

    solver = InnerLoopSolver(device=device)

    params = list(vision.head.parameters()) + list(world.parameters())
    opt = optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    mse = nn.MSELoss()

    loader = get_dataloader(
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        return_context=True,
        horizon_k=args.horizon_k,
        rollout_steps=args.rollout_steps,
        return_imu=args.return_imu,
        load_images=True,
        image_side=args.image_side,
        root_dir=args.data_root,
        verbose_sync=True,
    )

    # Step C: kernel scale calibration (optional)
    if args.auto_kernel_scales:
        # NOTE: uses the same loader; scans a prefix of batches.
        stats = estimate_kernel_scales_from_loader(
            loader=loader,
            device=device,
            max_batches=args.kernel_max_batches,
            q=args.kernel_q,
            verbose=True,
        )
        # Avoid degenerate zeros
        d0 = max(stats["d0"], 1e-3)
        v0 = max(stats["v0"], 1e-3)
        world.dyn.set_kernel_scales(
            d0=d0,
            v0=v0,
            d_clip=float(args.kernel_d_clip),
            v_clip=float(args.kernel_v_clip),
        )
        print(f"[kernel-scale] applied to model: d0={d0:.4f}, v0={v0:.4f}, "
              f"d_clip={args.kernel_d_clip:.2f}, v_clip={args.kernel_v_clip:.2f}")

    curves = {k: [] for k in ["traj", "acc", "imu", "roll", "phy", "res", "ctrl", "data", "total"]}
    best = float("inf")

    for epoch in range(args.epochs):
        vision.train()
        world.train()

        # Rollout weight warmup
        roll_w = 0.0
        if args.rollout_steps > 0 and args.lambda_roll > 0.0:
            warm = max(1, int(args.roll_warmup_epochs))
            roll_w = min(1.0, epoch / float(warm)) * args.lambda_roll

        # IMU weight warmup (prevents early drift)
        imu_w = 0.0
        if args.return_imu and args.lambda_imu > 0.0:
            warm = max(1, int(args.imu_warmup_epochs))
            imu_w = min(1.0, epoch / float(warm)) * args.lambda_imu

        # Optional phy teacher
        phy_w = 0.0
        if args.use_phy_teacher and args.phy_warmup_epochs > 0 and epoch < args.phy_warmup_epochs:
            phy_w = args.lambda_phy

        sums = {k: 0.0 for k in curves.keys()}
        n = 0

        for batch in loader:
            imgs, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H, a_imu_w, w_imu_b = _unpack_batch(batch, device)
            dt_ = dt.unsqueeze(-1) if dt.dim() == 1 else dt  # [B,1]

            # Vision context
            z = vision(imgs)

            # World model forward (a_pred is LINEAR accel in world by design)
            a_pred, w_pred, a_res, a_phy, a_data, act_raw = world(
                x.unsqueeze(1), v.unsqueeze(1), z, x_tgt, b3
            )
            a_pred = a_pred.squeeze(1)  # [B,3]

            # Targets from GT (linear acceleration implied by GT v)
            a_target = (v_next - v) / dt_
            a_target = torch.clamp(a_target, -80.0, 80.0)

            # Kinematic integration
            v_pred = v + a_pred * dt_
            x_pred = x + v * dt_ + 0.5 * a_pred * (dt_ ** 2)

            loss_traj = mse(x_pred, x_next) + float(args.lambda_vel) * mse(v_pred, v_next)
            loss_acc = mse(a_pred, a_target)

            # Rollout endpoint loss (scheme B)
            loss_roll = torch.tensor(0.0, device=device)
            if args.rollout_steps > 0 and roll_w > 0.0:
                T = int(args.rollout_steps)
                x_r = x
                v_r = v
                for _ in range(T):
                    a_r, _, _, _, _, _ = world(x_r.unsqueeze(1), v_r.unsqueeze(1), z, x_tgt, b3)
                    a_r = a_r.squeeze(1)
                    v_prev = v_r
                    v_r = v_r + a_r * dt_
                    x_r = x_r + v_prev * dt_ + 0.5 * a_r * (dt_ ** 2)
                loss_roll = mse(x_r, x_H) + float(args.lambda_vel) * mse(v_r, v_H)

            # IMU loss: a_imu_w should be LINEAR accel in world (dataset already did -g)
            loss_imu = torch.tensor(0.0, device=device)
            if args.return_imu:
                a_imu_w = torch.clamp(a_imu_w, -80.0, 80.0)
                # IMPORTANT FIX: do NOT subtract gravity here, because a_pred already is linear accel
                # and a_imu_w is expected to be linear accel by dataset convention.
                loss_imu = mse(a_pred, a_imu_w)

            # Optional teacher on w2,w3 (drag/ground)
            if phy_w > 0.0:
                v_b = v.unsqueeze(1)
                v_norm = torch.norm(v_b, dim=-1, keepdim=True).clamp_min(0.2)
                v_dir = v_b / v_norm
                z_hat = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=x.dtype).view(1, 1, 3)

                v2 = (torch.norm(v_b, dim=-1, keepdim=True) ** 2)
                h = x.unsqueeze(1)[:, :, 2:3]
                den = torch.nn.functional.softplus(h + 0.5) + 0.05
                gk = 1.0 / den

                b2 = v2 * (-v_dir)
                b3g = gk * z_hat

                w_star = solver.solve_w_star(
                    b2=b2, b3=b3g, a_target=a_target.unsqueeze(1),
                    w2_max=20.0, w3_max=20.0
                )
                loss_phy = mse(w_pred[:, :, 2:4], w_star[:, :, 2:4])
            else:
                loss_phy = torch.tensor(0.0, device=device)

            # Regularizers
            loss_res = (a_res ** 2).mean()
            loss_ctrl = (w_pred[:, :, 5:8] ** 2).mean() if w_pred.shape[-1] >= 8 else torch.tensor(0.0, device=device)
            loss_data = (a_data ** 2).mean()

            loss = (
                loss_traj
                + float(args.lambda_acc) * loss_acc
                + imu_w * loss_imu
                + roll_w * loss_roll
                + phy_w * loss_phy
                + float(args.lambda_res) * loss_res
                + float(args.lambda_ctrl) * loss_ctrl
                + float(args.lambda_data) * loss_data
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            sums["traj"] += float(loss_traj.detach().item())
            sums["acc"] += float(loss_acc.detach().item())
            sums["imu"] += float(loss_imu.detach().item())
            sums["roll"] += float(loss_roll.detach().item())
            sums["phy"] += float(loss_phy.detach().item())
            sums["res"] += float(loss_res.detach().item())
            sums["ctrl"] += float(loss_ctrl.detach().item())
            sums["data"] += float(loss_data.detach().item())
            sums["total"] += float(loss.detach().item())
            n += 1

        avgs = {k: sums[k] / max(1, n) for k in sums.keys()}
        for k in curves.keys():
            curves[k].append(avgs[k])

        print(
            f"Epoch {epoch:03d} | "
            f"traj={avgs['traj']:.4e} acc={avgs['acc']:.4e} "
            f"imu={avgs['imu']:.4e}(w={imu_w:.2e}) "
            f"roll={avgs['roll']:.4e}(w={roll_w:.2e}) "
            f"res={avgs['res']:.4e} ctrl={avgs['ctrl']:.4e} data={avgs['data']:.4e} "
            f"total={avgs['total']:.4e}"
        )

        # Save best by traj loss
        if avgs["traj"] < best:
            best = avgs["traj"]
            torch.save(
                {
                    "epoch": epoch,
                    "best_traj": best,
                    "vision": vision.state_dict(),
                    "world": world.state_dict(),
                    "config": vars(args),
                },
                ckpt_path,
            )
            print(f"[INFO] Saved best ckpt: {ckpt_path}")

    # Save curves
    tag = args.save_name.replace(".pt", "")
    for k, v in curves.items():
        np.save(os.path.join(args.results_dir, f"loss_{k}_{tag}.npy"), np.array(v, dtype=np.float64))
    print(f"[DONE] Saved curves to {args.results_dir}")


if __name__ == "__main__":
    main()
