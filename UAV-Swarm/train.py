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


def train():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)

    p.add_argument("--phy_warmup_epochs", type=int, default=8)
    p.add_argument("--horizon_k", type=int, default=10)

    # losses
    p.add_argument("--lambda_acc", type=float, default=0.5)       # accel supervision
    p.add_argument("--lambda_res", type=float, default=5e-4)       # keep residual tiny
    p.add_argument("--lambda_ctrl", type=float, default=2e-4)      # NEW: penalize w5,w6,w7 magnitude

    p.add_argument("--save_dir", type=str, default="checkpoints")
    p.add_argument("--save_name", type=str, default="physics_kan_v51.pt")

    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--loss_name", type=str, default="loss_physics_kan_v51.npy")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    vision = DinoVisionEncoder(z_dim=2).to(device)
    world = DroneWorldModel(z_dim=2).to(device)
    solver = InnerLoopSolver(device=device)

    params = list(vision.head.parameters()) + list(world.parameters())
    opt = optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    mse = nn.MSELoss()

    loader = get_dataloader(
        batch_size=args.batch_size,
        shuffle=True,
        return_context=True,
        horizon_k=args.horizon_k,
        num_workers=4,
    )

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    traj_curve, acc_curve, phy_curve, res_curve, ctrl_curve, total_curve = [], [], [], [], [], []
    best_traj = float("inf")
    ckpt_path = os.path.join(args.save_dir, args.save_name)

    for epoch in range(args.epochs):
        vision.train()
        world.train()

        phy_weight = 1.0 if args.phy_warmup_epochs <= 0 else min(1.0, epoch / float(args.phy_warmup_epochs))

        sum_traj = sum_acc = sum_phy = sum_res = sum_ctrl = sum_total = 0.0
        n = 0

        for batch in loader:
            imgs, x, v, x_next, v_next, dt, x_tgt, b3 = batch

            imgs = imgs.to(device)
            x = x.to(device)
            v = v.to(device)
            x_next = x_next.to(device)
            v_next = v_next.to(device)
            dt = dt.to(device)
            x_tgt = x_tgt.to(device)
            b3 = b3.to(device)

            dt_ = dt.unsqueeze(-1) if dt.dim() == 1 else dt

            z = vision(imgs)
            a_pred, w_pred, a_res, a_phy = world(x.unsqueeze(1), v.unsqueeze(1), z, x_tgt, b3)
            a_pred = a_pred.squeeze(1)

            a_target = (v_next - v) / dt_
            a_target = torch.clamp(a_target, -50.0, 50.0)

            v_pred = v + a_pred * dt_
            x_pred = x + v_pred * dt_

            loss_traj = mse(x_pred, x_next) + mse(v_pred, v_next)
            loss_acc = mse(a_pred, a_target)

            # w2/w3 teacher (same as before)
            v_b = v.unsqueeze(1)
            v_norm = torch.norm(v_b, dim=-1, keepdim=True).clamp_min(0.2)
            v_dir = v_b / v_norm
            z_hat = torch.tensor([0., 0., 1.], device=device, dtype=x.dtype).view(1, 1, 3)

            v2 = (torch.norm(v_b, dim=-1, keepdim=True) ** 2)
            h = x.unsqueeze(1)[:, :, 2:3]
            den = torch.nn.functional.softplus(h + 0.5) + 0.05
            gk = 1.0 / den

            b2 = v2 * (-v_dir)
            b3g = gk * z_hat

            w_star = solver.solve_w_star(
                b2=b2, b3=b3g,
                a_target=a_target.unsqueeze(1),
                w2_max=20.0, w3_max=20.0
            )
            loss_phy = mse(w_pred[:, :, 2:4], w_star[:, :, 2:4])

            # regularize residual + control weights
            loss_res = (a_res ** 2).mean()

            # NEW: penalize control weight magnitude to avoid saturation
            # w5,w6,w7 are indices 5,6,7 (if present)
            if w_pred.shape[-1] >= 8:
                loss_ctrl = (w_pred[:, :, 5:8] ** 2).mean()
            else:
                loss_ctrl = torch.tensor(0.0, device=device)

            loss = (
                loss_traj
                + args.lambda_acc * loss_acc
                + phy_weight * loss_phy
                + args.lambda_res * loss_res
                + args.lambda_ctrl * loss_ctrl
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            sum_traj += float(loss_traj.detach().item())
            sum_acc += float(loss_acc.detach().item())
            sum_phy += float(loss_phy.detach().item())
            sum_res += float(loss_res.detach().item())
            sum_ctrl += float(loss_ctrl.detach().item())
            sum_total += float(loss.detach().item())
            n += 1

        avg_traj = sum_traj / max(1, n)
        avg_acc = sum_acc / max(1, n)
        avg_phy = sum_phy / max(1, n)
        avg_res = sum_res / max(1, n)
        avg_ctrl = sum_ctrl / max(1, n)
        avg_total = sum_total / max(1, n)

        traj_curve.append(avg_traj)
        acc_curve.append(avg_acc)
        phy_curve.append(avg_phy)
        res_curve.append(avg_res)
        ctrl_curve.append(avg_ctrl)
        total_curve.append(avg_total)

        print(
            f"Epoch {epoch:03d} | traj={avg_traj:.4e} acc={avg_acc:.4e} "
            f"phy23={avg_phy:.4e} phy_w={phy_weight:.2f} "
            f"res={avg_res:.4e} ctrl={avg_ctrl:.4e} total={avg_total:.4e}"
        )

        if avg_traj < best_traj:
            best_traj = avg_traj
            torch.save(
                {
                    "epoch": epoch,
                    "best_traj": best_traj,
                    "vision": vision.state_dict(),
                    "world": world.state_dict(),
                    "horizon_k": args.horizon_k,
                },
                ckpt_path,
            )
            print(f"Saved best ckpt: {ckpt_path}")

    np.save(os.path.join(args.results_dir, args.loss_name), np.array(traj_curve, dtype=np.float64))
    np.save(os.path.join(args.results_dir, "loss_acc_physics_kan_v51.npy"), np.array(acc_curve, dtype=np.float64))
    np.save(os.path.join(args.results_dir, "loss_phy23_physics_kan_v51.npy"), np.array(phy_curve, dtype=np.float64))
    np.save(os.path.join(args.results_dir, "loss_res_physics_kan_v51.npy"), np.array(res_curve, dtype=np.float64))
    np.save(os.path.join(args.results_dir, "loss_ctrl_physics_kan_v51.npy"), np.array(ctrl_curve, dtype=np.float64))
    np.save(os.path.join(args.results_dir, "loss_total_physics_kan_v51.npy"), np.array(total_curve, dtype=np.float64))
    print("Saved curves to", args.results_dir)


if __name__ == "__main__":
    train()


