import os, json, time

import torch

import torch.nn as nn

from torch.utils.data import DataLoader

from tqdm import tqdm

from dataset import BoidsSequenceDataset

from models.vision import build_vision

from models.gnn import MessagePassingGNN

from models.heads import StateHead


class BoidsWorldModel(nn.Module):

    def __init__(self, vision_backbone: str, vision_dim: int, mixer: str, action_vocab: int = 3):
        super().__init__()

        self.vision = build_vision(vision_backbone, out_dim=vision_dim)

        # node input: vision + state(4) + action_emb(16 is inside GNN)

        node_dim = vision_dim + 4

        self.gnn = MessagePassingGNN(

            node_dim=node_dim,

            action_vocab=action_vocab,

            hidden=128,

            msg_dim=128,

            layers=3,

            mixer=mixer,

            k=8,

            kernel_banks=16,

        )

        self.head = StateHead(in_dim=node_dim, hidden=128, out_dim=4)

    def forward(self, obs, state, action):
        """

        obs: [B,N,3,H,W]

        state: [B,N,4]

        action: [B,N]

        """

        B, N = state.shape[:2]

        z = self.vision(obs.reshape(B * N, *obs.shape[2:]))  # [BN,vision_dim]

        z = z.reshape(B, N, -1)

        x0 = torch.cat([z, state], dim=-1)  # [B,N,node_dim]

        pos = state[..., 0:2]

        vel = state[..., 2:4]

        x = self.gnn(x0, pos=pos, vel=vel, action=action)

        pred = self.head(x)  # [B,N,4]

        return pred


def run_train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.out_dir, exist_ok=True)

    train_ds = BoidsSequenceDataset(args.data_root, "train")

    val_ds = BoidsSequenceDataset(args.data_root, "val")

    train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, pin_memory=True)

    val_dl = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=args.workers, pin_memory=True)

    model = BoidsWorldModel(args.vision_backbone, args.vision_dim, args.mixer).to(device)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)

    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    best_val = float("inf")

    log_path = os.path.join(args.out_dir, "train_log.jsonl")

    cfg_path = os.path.join(args.out_dir, "config.json")

    with open(cfg_path, "w") as f:

        json.dump(vars(args), f, indent=2)

    def eval_epoch():

        model.eval()

        loss_sum, n = 0.0, 0

        with torch.no_grad():
            for batch in val_dl:
                obs = batch["obs"].to(device)  # [B,N,3,H,W]

                state = batch["state"].to(device)  # [B,N,4]

                action = batch["action"].to(device)  # [B,N]

                target = batch["target"].to(device)  # [B,N,4]

                pred = model(obs, state, action)

                loss = F.mse_loss(pred, target)

                loss_sum += loss.item() * obs.size(0)

                n += obs.size(0)

        return loss_sum / max(n, 1)

    import torch.nn.functional as F

    for epoch in range(1, args.epochs + 1):

        model.train()

        t0 = time.time()

        loss_sum, n = 0.0, 0

        for batch in tqdm(train_dl, desc=f"epoch {epoch}/{args.epochs}"):
            obs = batch["obs"].to(device)

            state = batch["state"].to(device)

            action = batch["action"].to(device)

            target = batch["target"].to(device)

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=args.amp):
                pred = model(obs, state, action)

                loss = F.mse_loss(pred, target)

            scaler.scale(loss).backward()

            scaler.step(opt)

            scaler.update()

            loss_sum += loss.item() * obs.size(0)

            n += obs.size(0)

        train_loss = loss_sum / max(n, 1)

        val_loss = eval_epoch()

        dt = time.time() - t0

        rec = {"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss, "sec": dt}

        with open(log_path, "a") as f:

            f.write(json.dumps(rec) + "\n")

        ckpt = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "val_mse": val_loss}

        torch.save(ckpt, os.path.join(args.out_dir, "last.pth"))

        if val_loss < best_val:
            best_val = val_loss

            torch.save(ckpt, os.path.join(args.out_dir, "best.pth"))

    print(f"[done] best val mse = {best_val:.6f}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()

    ap.add_argument("--data_root", type=str, default="data/boids")

    ap.add_argument("--out_dir", type=str, default="out/boids_physick")

    ap.add_argument("--mixer", type=str, default="physick", choices=["physick", "mlp", "kan"])

    ap.add_argument("--vision_backbone", type=str, default="smallcnn", choices=["smallcnn", "dinov2"])

    ap.add_argument("--vision_dim", type=int, default=64)

    ap.add_argument("--bs", type=int, default=16)

    ap.add_argument("--epochs", type=int, default=30)

    ap.add_argument("--lr", type=float, default=2e-4)

    ap.add_argument("--workers", type=int, default=4)

    ap.add_argument("--amp", action="store_true")

    args = ap.parse_args()

    run_train(args)

