import os

import json

import glob

import argparse

import numpy as np

import torch

from torch.utils.data import DataLoader

# NOTE: keep your local imports as-is

from dataset import BoidsSequenceDataset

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


def _finite_report(name: str, x: torch.Tensor):
    x_f = x.detach()

    finite = torch.isfinite(x_f)

    if finite.all():
        return True

    n_bad = (~finite).sum().item()

    print(f"[nan-check] {name} has non-finite values: {n_bad}/{x_f.numel()}")

    try:

        x_ok = x_f[finite]

        if x_ok.numel() > 0:
            print(f"[nan-check] {name} finite min/max/mean:",

                  x_ok.min().item(), x_ok.max().item(), x_ok.mean().item())

    except Exception:

        pass

    return False


@torch.no_grad()
def eval_one_step(model, dl, device, amp: bool, force_fp32: bool):
    """

    Expects batch keys:

      obs:    [B,N,3,H,W]

      state:  [B,N,4]

      action: [B,N]

      target: [B,N,4]   (GT next-state)

    Returns scalar pos_mse, vel_mse (averaged over all samples).

    """

    pos_mse_sum = 0.0

    vel_mse_sum = 0.0

    n_sum = 0

    for it, batch in enumerate(dl):

        obs = batch["obs"].to(device)

        state = batch["state"].to(device)

        action = batch["action"].to(device)

        target = batch["target"].to(device)

        ok = True

        ok &= _finite_report("obs", obs)

        ok &= _finite_report("state", state)

        ok &= _finite_report("action", action.float())

        ok &= _finite_report("target", target)

        if not ok:
            raise RuntimeError(f"[eval] Non-finite data found at batch {it}. Fix dataset generation first.")

        use_amp = amp and (device.type == "cuda") and (not force_fp32)

        with torch.cuda.amp.autocast(enabled=use_amp):

            pred = model(obs, state, action)

        if not _finite_report("pred", pred):

            print("[eval] NaN/Inf in pred at batch", it)

            finite = torch.isfinite(pred)

            if finite.any():
                p_ok = pred[finite]

                print("[eval] pred finite min/max/mean:", p_ok.min().item(), p_ok.max().item(), p_ok.mean().item())

            dp_raw = pred[..., 0:2] - target[..., 0:2]

            print("[eval] raw dp finite?", torch.isfinite(dp_raw).all().item())

            raise RuntimeError("Model produced non-finite outputs. See diagnostics above.")

        dp = minimum_image(pred[..., 0:2] - target[..., 0:2])

        dv = pred[..., 2:4] - target[..., 2:4]

        if not torch.isfinite(dp).all() or not torch.isfinite(dv).all():
            raise RuntimeError(f"[eval] Non-finite error tensors at batch {it}.")

        B, N = state.shape[0], state.shape[1]

        count = B * N

        pos_mse_sum += (dp ** 2).mean().item() * count

        vel_mse_sum += (dv ** 2).mean().item() * count

        n_sum += count

    pos_mse = pos_mse_sum / max(1, n_sum)

    vel_mse = vel_mse_sum / max(1, n_sum)

    return float(pos_mse), float(vel_mse)


def run_eval(args):
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    pattern = os.path.join(args.data_root, "test_*.npz")

    files = sorted(glob.glob(pattern))

    if len(files) == 0:
        raise FileNotFoundError(f"[eval] No test files found with pattern: {pattern}")

    ds = BoidsSequenceDataset(args.data_root, split="test")

    dl = DataLoader(

        ds,

        batch_size=args.bs,

        shuffle=False,

        num_workers=args.workers,

        pin_memory=(device.type == "cuda"),

        drop_last=False,

    )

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

    pos_mse, vel_mse = eval_one_step(model, dl, device=device, amp=args.amp, force_fp32=args.force_fp32)

    # IMPORTANT: your plot.py expects curves; since current dataset is one-step,

    # we export "flat curves" of length horizon by repeating the one-step MSE.

    H = int(args.horizon)

    pos_curve = [pos_mse] * H

    vel_curve = [vel_mse] * H

    summary = {

        "ckpt": ckpt_path,

        "data_root": args.data_root,

        "split": "test",

        "mode": "one_step",

        "mixer": args.mixer,

        "vision_backbone": args.vision_backbone,

        "vision_dim": int(args.vision_dim),

        "amp": bool(args.amp),

        "force_fp32": bool(args.force_fp32),

        # scalars

        "pos_mse": float(pos_mse),

        "vel_mse": float(vel_mse),

        # curves (for plot.py compatibility)

        "pos_mse_curve": pos_curve,

        "vel_mse_curve": vel_curve,

        "horizon": H,

    }

    out_json = os.path.join(args.out_dir, "eval_summary.json")

    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("[eval] one-step pos_mse:", pos_mse)

    print("[eval] one-step vel_mse:", vel_mse)

    print("[eval] wrote curves length:", H)

    print("[eval] saved:", out_json)


def make_parser():
    p = argparse.ArgumentParser()

    p.add_argument("--data_root", type=str, required=True)

    p.add_argument("--ckpt", type=str, required=True)

    p.add_argument("--out_dir", type=str, required=True)

    p.add_argument("--mixer", type=str, default="physick", choices=["physick", "mlp", "kan"])

    p.add_argument("--vision_backbone", type=str, default="smallcnn")

    p.add_argument("--vision_dim", type=int, default=64)

    p.add_argument("--action_vocab", type=int, default=3)

    p.add_argument("--horizon", type=int, default=50, help="export curve length for plotting")

    p.add_argument("--bs", type=int, default=16)

    p.add_argument("--workers", type=int, default=4)

    p.add_argument("--amp", action="store_true")

    p.add_argument("--force_fp32", action="store_true",

                   help="disable autocast even if --amp is set (diagnose NaNs)")

    p.add_argument("--cpu", action="store_true")

    return p


if __name__ == "__main__":
    args = make_parser().parse_args()

    run_eval(args)




