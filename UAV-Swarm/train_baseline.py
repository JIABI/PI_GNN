import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_dataloader
from vision import DinoVisionEncoder
from physics_kan import BlackBoxMLP, BlackBoxKAN


def train_baseline(model_type="baseline_mlp", epochs=20, batch_size=32, horizon_k=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {model_type} on {device}")

    vision = DinoVisionEncoder(z_dim=2).to(device)
    if model_type == "baseline_mlp":
        world = BlackBoxMLP(z_dim=2).to(device)
        out_name = "loss_baseline_mlp_ctx.npy"
        ckpt_name = "baseline_mlp_ctx.pt"
    elif model_type == "basic_kan":
        world = BlackBoxKAN(z_dim=2).to(device)
        out_name = "loss_basic_kan_ctx.npy"
        ckpt_name = "basic_kan_ctx.pt"
    else:
        raise ValueError(model_type)

    params = list(vision.head.parameters()) + list(world.parameters())
    opt = optim.AdamW(params, lr=5e-4, weight_decay=1e-4)
    mse = nn.MSELoss()

    loader = get_dataloader(
        batch_size=batch_size,
        shuffle=True,
        return_context=True,   # <-- key change
        horizon_k=horizon_k,
        num_workers=4,
    )

    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    curve = []
    best = float("inf")
    for epoch in range(epochs):
        vision.train()
        world.train()

        tot = 0.0
        n = 0
        for imgs, x, v, x_next, v_next, dt, x_tgt, b3 in loader:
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
            a = world(x.unsqueeze(1), v.unsqueeze(1), z, x_tgt, b3).squeeze(1)  # [B,3]

            v_pred = v + a * dt_
            x_pred = x + v_pred * dt_

            loss = mse(x_pred, x_next) + mse(v_pred, v_next)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            tot += float(loss.detach().item())
            n += 1

        avg = tot / max(1, n)
        curve.append(avg)
        print(f"[{model_type}] Epoch {epoch:03d} | loss={avg:.6e}")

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
                },
                os.path.join("checkpoints", ckpt_name),
            )
            print("Saved best:", os.path.join("checkpoints", ckpt_name))

    np.save(os.path.join("results", out_name), np.array(curve, dtype=np.float64))
    print("Saved:", os.path.join("results", out_name))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["baseline_mlp", "basic_kan"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--horizon_k", type=int, default=10)
    a = p.parse_args()
    train_baseline(a.model, a.epochs, a.batch_size, a.horizon_k)

