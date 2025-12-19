import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_dataloader
from vision import DinoVisionEncoder
from physics_kan import BlackBoxMLP, BlackBoxKAN


def _unpack_batch(batch, device):
    """
    dataset.py outputs:
      - 10: (img, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H)
      - 12: (img, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H, a_imu_w, w_imu_b)
    Baseline ignores IMU by default but we keep compatibility.

    Returns:
      imgs, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H
    """
    if len(batch) == 10:
        imgs, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H = batch
    elif len(batch) == 12:
        imgs, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H, _, _ = batch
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
    return imgs, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H


def train_baseline(
    model_type="baseline_mlp",
    epochs=20,
    batch_size=64,
    horizon_k=10,
    rollout_steps=5,
    lambda_roll=0.2,
    roll_warmup_epochs=5,
    lambda_vel=10.0,
    data_root="data",
    image_side="right",
    num_workers=4,
    lr=5e-4,
    weight_decay=1e-4,
    save_dir="checkpoints",
    results_dir="results",
    save_name=None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training {model_type} on {device}")

    vision = DinoVisionEncoder(z_dim=2).to(device)
    if model_type == "baseline_mlp":
        world = BlackBoxMLP(z_dim=2).to(device)
        out_name = "loss_baseline_mlp_ctx.npy"
        ckpt_name = "baseline_mlp_ctx.pt"
    elif model_type == "basic_kan":
        world = BlackBoxKAN(z_dim=2).to(device)
        out_name = "loss_basic_kan_ctx.npy"
        ckpt_name = "baseline_kan_ctx.pt"
    else:
        raise ValueError(model_type)

    if save_name is not None:
        ckpt_name = save_name

    params = list(vision.head.parameters()) + list(world.parameters())
    opt = optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    mse = nn.MSELoss()

    loader = get_dataloader(
        batch_size=batch_size,
        shuffle=True,
        return_context=True,
        return_imu=False,          # baseline does not use IMU; keep False for fairness
        horizon_k=horizon_k,
        rollout_steps=rollout_steps,
        num_workers=num_workers,
        root_dir=data_root,
        image_side=image_side,
        verbose_sync=False,
    )

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    curve = []
    best = float("inf")

    for epoch in range(epochs):
        vision.train()
        world.train()

        # rollout warmup
        roll_w = 0.0
        if rollout_steps > 0 and lambda_roll > 0.0:
            warm = max(1, int(roll_warmup_epochs))
            roll_w = min(1.0, epoch / float(warm)) * float(lambda_roll)

        tot = 0.0
        n = 0
        for batch in loader:
            imgs, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H = _unpack_batch(batch, device)
            dt_ = dt.unsqueeze(-1) if dt.dim() == 1 else dt  # [B,1]

            z = vision(imgs)
            a = world(x.unsqueeze(1), v.unsqueeze(1), z, x_tgt, b3).squeeze(1)  # [B,3]

            # FAIR kinematics (match PhysicsKAN train/eval)
            v_pred = v + a * dt_
            x_pred = x + v * dt_ + 0.5 * a * (dt_ ** 2)

            loss_one = mse(x_pred, x_next) + float(lambda_vel) * mse(v_pred, v_next)

            # Rollout endpoint supervision (scheme B)
            loss_roll = torch.tensor(0.0, device=device)
            if rollout_steps > 0 and roll_w > 0.0:
                T = int(rollout_steps)
                x_r = x
                v_r = v
                for _ in range(T):
                    a_r = world(x_r.unsqueeze(1), v_r.unsqueeze(1), z, x_tgt, b3).squeeze(1)
                    v_prev = v_r
                    v_r = v_r + a_r * dt_
                    x_r = x_r + v_prev * dt_ + 0.5 * a_r * (dt_ ** 2)
                loss_roll = mse(x_r, x_H) + float(lambda_vel) * mse(v_r, v_H)

            loss = loss_one + roll_w * loss_roll

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            tot += float(loss.detach().item())
            n += 1

        avg = tot / max(1, n)
        curve.append(avg)
        print(f"[{model_type}] Epoch {epoch:03d} | loss={avg:.6e} | roll_w={roll_w:.2e}")

        if avg < best:
            best = avg
            torch.save(
                {
                    "epoch": epoch,
                    "best": best,
                    "vision": vision.state_dict(),
                    "world": world.state_dict(),
                    "model_type": model_type,
                    "horizon_k": horizon_k,
                    "rollout_steps": rollout_steps,
                    "lambda_vel": lambda_vel,
                },
                os.path.join(save_dir, ckpt_name),
            )
            print("Saved best:", os.path.join(save_dir, ckpt_name))

    np.save(os.path.join(results_dir, out_name), np.array(curve, dtype=np.float64))
    print("Saved:", os.path.join(results_dir, out_name))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["baseline_mlp", "basic_kan"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--horizon_k", type=int, default=10)

    # Fair rollout settings
    p.add_argument("--rollout_steps", type=int, default=5)
    p.add_argument("--lambda_roll", type=float, default=0.2)
    p.add_argument("--roll_warmup_epochs", type=int, default=5)
    p.add_argument("--lambda_vel", type=float, default=10.0)

    # Data / IO
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--image_side", type=str, default="right")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--save_dir", type=str, default="checkpoints")
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--save_name", type=str, default=None)

    a = p.parse_args()
    train_baseline(
        model_type=a.model,
        epochs=a.epochs,
        batch_size=a.batch_size,
        horizon_k=a.horizon_k,
        rollout_steps=a.rollout_steps,
        lambda_roll=a.lambda_roll,
        roll_warmup_epochs=a.roll_warmup_epochs,
        lambda_vel=a.lambda_vel,
        data_root=a.data_root,
        image_side=a.image_side,
        num_workers=a.num_workers,
        lr=a.lr,
        weight_decay=a.weight_decay,
        save_dir=a.save_dir,
        results_dir=a.results_dir,
        save_name=a.save_name,
    )


