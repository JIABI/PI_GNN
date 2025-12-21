import os

import json

import glob

import argparse

import numpy as np

import torch

from torch.utils.data import DataLoader

from dataset_seq import BoidsRolloutDataset

from models.BoidsWorldModel import BoidsWorldModel


def minimum_image(dp: torch.Tensor) -> torch.Tensor:
    return (dp + 0.5) % 1.0 - 0.5


def load_latest_ckpt(path: str) -> str:
    if os.path.isfile(path):
        return path

    assert os.path.isdir(path), f"ckpt path not found: {path}"

    for name in ["best.pth", "last.pth"]:

        cand = os.path.join(path, name)

        if os.path.isfile(cand):
            return cand

    pths = sorted(glob.glob(os.path.join(path, "*.pth")), key=os.path.getmtime)

    assert len(pths) > 0, f"No .pth checkpoints found in {path}"

    return pths[-1]


@torch.no_grad()
def rollout_mse(model, batch, device, amp: bool):
    """

    batch:

      obs:   [B,T,N,3,H,W]

      state: [B,T,N,4]

      action:[B,T-1,N]

    closed-loop rollout from t=0

    returns pos_mse_curve [T-1], vel_mse_curve [T-1]

    """

    obs = batch["obs"].to(device)

    state_gt = batch["state"].to(device)

    action = batch["action"].to(device)

    B, T, N, _ = state_gt.shape

    pos_curve = []

    vel_curve = []

    state = state_gt[:, 0].clone()  # [B,N,4]

    for t in range(T - 1):
        obs_t = obs[:, t]  # [B,N,3,H,W]

        act_t = action[:, t]  # [B,N]

        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            pred_next = model(obs_t, state, act_t)  # absolute next-state

        gt_next = state_gt[:, t + 1]

        dp = minimum_image(pred_next[..., 0:2] - gt_next[..., 0:2])

        dv = pred_next[..., 2:4] - gt_next[..., 2:4]

        pos_curve.append((dp ** 2).mean().item())

        vel_curve.append((dv ** 2).mean().item())

        state = pred_next  # closed-loop

    return np.array(pos_curve, dtype=np.float64), np.array(vel_curve, dtype=np.float64)


def run(args):
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    ds = BoidsRolloutDataset(args.data_root, split=args.split, window=args.window, stride=args.stride)

    dl = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=args.workers,

                    pin_memory=(device.type == "cuda"), drop_last=False)

    model = BoidsWorldModel(

        vision_backbone=args.vision_backbone,

        vision_dim=args.vision_dim,

        mixer=args.mixer,

        action_vocab=args.action_vocab,

    ).to(device)

    ckpt_path = load_latest_ckpt(args.ckpt)

    ckpt = torch.load(ckpt_path, map_location="cpu")

    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    model.load_state_dict(state_dict, strict=True)

    model.eval()

    all_pos = []

    all_vel = []

    for batch in dl:
        pc, vc = rollout_mse(model, batch, device=device, amp=args.amp)

        all_pos.append(pc)

        all_vel.append(vc)

    pos_mean = np.stack(all_pos, axis=0).mean(axis=0)

    vel_mean = np.stack(all_vel, axis=0).mean(axis=0)

    summary = {

        "mode": "rollout",

        "ckpt": ckpt_path,

        "data_root": args.data_root,

        "split": args.split,

        "mixer": args.mixer,

        "vision_backbone": args.vision_backbone,

        "vision_dim": int(args.vision_dim),

        "window": int(args.window),

        "pos_mse_curve": pos_mean.tolist(),

        "vel_mse_curve": vel_mean.tolist(),

        "pos_mse@1": float(pos_mean[0]),

        "pos_mse@5": float(pos_mean[min(4, len(pos_mean) - 1)]),

        "pos_mse@10": float(pos_mean[min(9, len(pos_mean) - 1)]),

        "pos_mse@50": float(pos_mean[min(49, len(pos_mean) - 1)]),

    }

    out_json = os.path.join(args.out_dir, "eval_summary.json")

    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    np.save(os.path.join(args.out_dir, "rollout_pos_mse.npy"), pos_mean)

    np.save(os.path.join(args.out_dir, "rollout_vel_mse.npy"), vel_mean)

    print("[eval_rollout] saved:", out_json)


def make_parser():
    p = argparse.ArgumentParser()

    p.add_argument("--data_root", type=str, required=True)

    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])

    p.add_argument("--ckpt", type=str, required=True)

    p.add_argument("--out_dir", type=str, required=True)

    p.add_argument("--mixer", type=str, default="physick", choices=["physick", "mlp", "kan"])

    p.add_argument("--vision_backbone", type=str, default="smallcnn")

    p.add_argument("--vision_dim", type=int, default=64)

    p.add_argument("--action_vocab", type=int, default=3)

    p.add_argument("--window", type=int, default=51, help="T = horizon+1")

    p.add_argument("--stride", type=int, default=5)

    p.add_argument("--bs", type=int, default=16)

    p.add_argument("--workers", type=int, default=4)

    p.add_argument("--amp", action="store_true")

    p.add_argument("--cpu", action="store_true")

    return p


if __name__ == "__main__":
    args = make_parser().parse_args()

    run(args)

