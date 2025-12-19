import argparse
import json
import os
from typing import Tuple, Dict, Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import matplotlib.pyplot as plt

from dataset import UzhFpvDataset
from vision import DinoVisionEncoder
from physics_kan import DroneWorldModel, BlackBoxMLP, BlackBoxKAN


# ------------------------------------------------------------
# IMPORTANT: After our fixes
#   - dataset returns a_imu_w as LINEAR acceleration in world (R*a_body - g)
#   - PhysicsKAN a_pred is also LINEAR acceleration in world ( ... - g inside model )
# Therefore:
#   imu_acc_mse = mse(a_pred, a_imu_w)
# ------------------------------------------------------------
IMU_IS_LINEAR_ACCEL = True


def make_split(ds, test_ratio: float = 0.2, seed: int = 0):
    n = len(ds)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_test = int(round(n * float(test_ratio)))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return Subset(ds, train_idx.tolist()), Subset(ds, test_idx.tolist())


@torch.no_grad()
def forward_accel(world, x, v, z, x_tgt, b3):
    """
    Unify interface:
      - PhysicsKAN returns (a_pred, ...) with shape [B,1,3] or [B,3]
      - Baselines return a_pred only with shape [B,1,3] or [B,3]
    Inputs x,v are [B,3].
    Output a is [B,3].
    """
    out = world(x.unsqueeze(1), v.unsqueeze(1), z, x_tgt, b3)
    if isinstance(out, (tuple, list)):
        a = out[0]
    else:
        a = out
    if a.dim() == 3:
        a = a.squeeze(1)
    return a


def plot_comparison(one_step_metrics: dict, rollout_metrics: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    methods = list(one_step_metrics.keys())

    keys = []
    for k in ["traj_mse", "pos_mse", "vel_mse", "imu_acc_mse"]:
        if all((k in one_step_metrics[m]) for m in methods):
            keys.append(k)

    for k in keys:
        vals = [one_step_metrics[m][k] for m in methods]
        plt.figure()
        plt.bar(methods, vals)
        plt.yscale("log")
        plt.title(f"One-step {k}")
        plt.ylabel(k)
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"one_step_{k}.png"), dpi=160)
        plt.close()

    sample = next(iter(rollout_metrics.values()))
    Hs = []
    for kk in sample.keys():
        if kk.startswith("pos_l2_mean@"):
            Hs.append(int(kk.split("@")[1]))
    Hs = sorted(set(Hs))

    def plot_roll(kind: str, fname: str):
        plt.figure()
        for m in methods:
            ys = [rollout_metrics[m].get(f"{kind}@{H}", np.nan) for H in Hs]
            plt.plot(Hs, ys, marker="o", label=m)
        plt.xlabel("Horizon (steps)")
        plt.ylabel(kind)
        plt.title(f"Multi-horizon rollout: {kind}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=160)
        plt.close()

    plot_roll("pos_l2_mean", "rollout_pos_l2.png")
    plot_roll("vel_l2_mean", "rollout_vel_l2.png")


@torch.no_grad()
def precompute_z_cache(ds: UzhFpvDataset, vision: torch.nn.Module, device: torch.device,
                       batch_size: int = 64, num_workers: int = 0):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    zs = []
    vision.eval()
    for batch in loader:
        imgs = batch[0].to(device)
        z = vision(imgs)
        zs.append(z.detach().cpu())
    return torch.cat(zs, dim=0)


def _to_tensor3(x, device):
    if torch.is_tensor(x):
        t = x.to(device).float()
    else:
        t = torch.from_numpy(np.asarray(x)).to(device).float()
    return t


def get_state_any(ds: UzhFpvDataset, idx: int) -> Dict[str, Any]:
    out = {"x": None, "v": None, "dt": None, "b3": None, "x_tgt": None}

    if hasattr(ds, "data") and isinstance(ds.data, list) and len(ds.data) > idx:
        row = ds.data[idx]
        if isinstance(row, dict):
            out["x"] = row.get("x", None)
            out["v"] = row.get("v", None)
            out["dt"] = row.get("dt", None)
            out["b3"] = row.get("b3", None)

    if (out["x"] is None) or (out["v"] is None) or (out["dt"] is None) or (out["b3"] is None):
        if hasattr(ds, "get_state"):
            st = ds.get_state(idx)
            if isinstance(st, dict):
                out["x"] = st.get("x", out["x"])
                out["v"] = st.get("v", out["v"])
                out["dt"] = st.get("dt", out["dt"])
                out["b3"] = st.get("b3", out["b3"])
                out["x_tgt"] = st.get("x_tgt", out["x_tgt"])
            elif isinstance(st, (tuple, list)):
                if len(st) >= 7:
                    out["x"] = st[0]
                    out["v"] = st[1]
                    out["dt"] = st[4]
                    out["x_tgt"] = st[5]
                    out["b3"] = st[6]

    if out["x_tgt"] is None:
        K = getattr(ds, "horizon_k", 10)
        if hasattr(ds, "data") and isinstance(ds.data, list):
            j1 = min(len(ds.data) - 1, idx + int(K))
            xs = []
            for j in range(idx + 1, j1 + 1):
                rowj = ds.data[j]
                if isinstance(rowj, dict) and ("x" in rowj):
                    xs.append(np.asarray(rowj["x"], dtype=np.float32))
            if len(xs) > 0:
                out["x_tgt"] = np.mean(np.stack(xs, axis=0), axis=0)

    return out


def _unpack_eval_batch(batch, device):
    """
    Compatible with:
      OLD:
        len=6:  (img, x, v, x_next, v_next, dt)
        len=8:  (img, x, v, x_next, v_next, dt, x_tgt, b3)
        len=10: (img, x, v, x_next, v_next, dt, x_tgt, b3, a_imu_w, w_imu_b)  [old]
      NEW (scheme B):
        len=10: (img, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H)
        len=12: (img, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H, a_imu_w, w_imu_b)
    Returns tensors on device.
    """
    a_imu_w = None
    w_imu_b = None
    x_H = None
    v_H = None

    if len(batch) == 6:
        imgs, x, v, x_next, v_next, dt = batch
        x_tgt = torch.zeros_like(x)
        b3 = torch.zeros_like(x)

    elif len(batch) == 8:
        imgs, x, v, x_next, v_next, dt, x_tgt, b3 = batch

    elif len(batch) == 10:
        # ambiguity: old imu vs new rollout. treat as new rollout by default.
        imgs, x, v, x_next, v_next, dt, x_tgt, b3, t8, t9 = batch
        x_H, v_H = t8, t9
        a_imu_w = torch.zeros_like(x)
        w_imu_b = torch.zeros_like(x)

    elif len(batch) == 12:
        imgs, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H, a_imu_w, w_imu_b = batch

    else:
        raise ValueError(f"Unexpected batch length={len(batch)}")

    if x_H is None:
        x_H = x_next
    if v_H is None:
        v_H = v_next
    if a_imu_w is None:
        a_imu_w = torch.zeros_like(x)
    if w_imu_b is None:
        w_imu_b = torch.zeros_like(x)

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

    return {
        "imgs": imgs,
        "x": x,
        "v": v,
        "x_next": x_next,
        "v_next": v_next,
        "dt": dt,
        "x_tgt": x_tgt,
        "b3": b3,
        "x_H": x_H,
        "v_H": v_H,
        "a_imu_w": a_imu_w,
        "w_imu_b": w_imu_b,
    }


@torch.no_grad()
def eval_one_step(test_loader: DataLoader, vision: torch.nn.Module, world: torch.nn.Module,
                  device: torch.device, dbg_first_batch: bool = True):
    mse = torch.nn.MSELoss(reduction="mean")

    sum_pos = 0.0
    sum_vel = 0.0
    sum_imu = 0.0
    n = 0

    vision.eval()
    world.eval()

    dbg_printed = False

    for batch in test_loader:
        pack = _unpack_eval_batch(batch, device)

        imgs = pack["imgs"]
        x = pack["x"]
        v = pack["v"]
        x_next = pack["x_next"]
        v_next = pack["v_next"]
        dt = pack["dt"]
        b3 = pack["b3"]
        a_imu_w = pack["a_imu_w"]

        dt_ = dt.unsqueeze(-1) if dt.dim() == 1 else dt  # [B,1]

        z = vision(imgs)
        # IMPORTANT: x_tgt for PhysicsKAN should be x_tgt (horizon-k target).
        # But for one-step prediction metrics, using x_next is acceptable and matches prior script.
        a_pred = forward_accel(world, x, v, z, x_next, b3)  # [B,3]

        if dbg_first_batch and (not dbg_printed):
            dbg_printed = True
            dv_gt = (v_next - v)  # [B,3]
            dv_imu = a_imu_w * dt_
            dv_pred = a_pred * dt_

            print("\n[DBG] shapes:",
                  "a_pred", tuple(a_pred.shape),
                  "a_imu_w", tuple(a_imu_w.shape),
                  "x", tuple(x.shape),
                  "v", tuple(v.shape),
                  "dt", tuple(dt.shape),
                  "z", tuple(z.shape))
            print("[DBG] mean z:",
                  "a_pred_z", float(a_pred[:, 2].mean()),
                  "a_imu_z", float(a_imu_w[:, 2].mean()),
                  "diff_z", float((a_pred - a_imu_w)[:, 2].mean()))
            print("[DBG] mean norms:",
                  "||a_pred||", float(a_pred.norm(dim=-1).mean()),
                  "||a_imu||", float(a_imu_w.norm(dim=-1).mean()),
                  "||diff||", float((a_pred - a_imu_w).norm(dim=-1).mean()))
            print("[DBG] dv norms(mean):",
                  "||dv_gt||", float(dv_gt.norm(dim=-1).mean()),
                  "||dv_imu||", float(dv_imu.norm(dim=-1).mean()),
                  "||dv_pred||", float(dv_pred.norm(dim=-1).mean()))
            print("[DBG] dv z means:",
                  "dv_gt_z", float(dv_gt[:, 2].mean()),
                  "dv_imu_z", float(dv_imu[:, 2].mean()),
                  "dv_pred_z", float(dv_pred[:, 2].mean()))

        # one-step kinematics
        v_pred = v + a_pred * dt_
        x_pred = x + v * dt_ + 0.5 * a_pred * (dt_ ** 2)

        sum_pos += float(mse(x_pred, x_next).item())
        sum_vel += float(mse(v_pred, v_next).item())

        a_imu_c = torch.clamp(a_imu_w, -80.0, 80.0)
        # IMPORTANT FIX: IMU is linear accel; do NOT subtract gravity in eval.
        sum_imu += float(mse(a_pred, a_imu_c).item())

        n += 1

    pos_mse = sum_pos / max(1, n)
    vel_mse = sum_vel / max(1, n)
    imu_acc_mse = sum_imu / max(1, n)

    return {
        "pos_mse": pos_mse,
        "vel_mse": vel_mse,
        "traj_mse": pos_mse + vel_mse,
        "imu_acc_mse": imu_acc_mse,
    }


@torch.no_grad()
def eval_multi_horizon(
    ds: UzhFpvDataset,
    vision: torch.nn.Module,
    world: torch.nn.Module,
    device: torch.device,
    horizons: Tuple[int, ...] = (5, 10, 20, 50),
    max_starts: int = 2000,
    z_cache: torch.Tensor = None,
    z_cache_no_images: bool = False,
    blowup_vel_thresh: float = 50.0,
    blowup_pos_thresh: float = 200.0,
    teacher_force_b3: bool = True,
):
    Hs = list(horizons)
    out = {}
    counts = {h: 0 for h in Hs}
    sum_pos = {h: 0.0 for h in Hs}
    sum_vel = {h: 0.0 for h in Hs}

    blowups = 0
    Hmax = max(Hs)

    N = len(ds)
    step = max(1, N // max_starts)
    starts = list(range(0, N - Hmax - 1, step))[:max_starts]

    vision.eval()
    world.eval()

    if z_cache_no_images:
        z_cache = torch.zeros((len(ds), 2), dtype=torch.float32)

    for i0 in starts:
        st0 = get_state_any(ds, i0)
        x0 = _to_tensor3(st0["x"], device).view(1, 3)
        v0 = _to_tensor3(st0["v"], device).view(1, 3)
        b3_0 = _to_tensor3(st0["b3"], device).view(1, 3)

        if z_cache is not None:
            z = z_cache[i0].to(device).view(1, -1).float()
        else:
            batch0 = ds[i0]
            imgs0 = batch0[0].unsqueeze(0).to(device)
            z = vision(imgs0)

        x_tgt0 = st0.get("x_tgt", None)
        if x_tgt0 is None:
            x_tgt = x0.clone()
        else:
            x_tgt = _to_tensor3(x_tgt0, device).view(1, 3)

        x_r = x0.clone()
        v_r = v0.clone()

        ok = True
        traj = []

        for t in range(1, Hmax + 1):
            st_t = get_state_any(ds, i0 + t)
            dt_t = st_t.get("dt", None)
            if dt_t is None:
                dt = 0.01
            else:
                dt = float(dt_t) if not torch.is_tensor(dt_t) else float(dt_t.item())
            dt_ = torch.tensor([[max(dt, 1e-4)]], device=device, dtype=torch.float32)

            if teacher_force_b3:
                b3_t = _to_tensor3(st_t["b3"], device).view(1, 3)
            else:
                b3_t = b3_0

            a = forward_accel(world, x_r.view(1, 3), v_r.view(1, 3), z, x_tgt, b3_t)
            v_prev = v_r
            v_r = v_r + a * dt_
            x_r = x_r + v_prev * dt_ + 0.5 * a * (dt_ ** 2)
            traj.append((x_r.clone(), v_r.clone()))

            if torch.norm(v_r).item() > blowup_vel_thresh or torch.norm(x_r).item() > blowup_pos_thresh:
                ok = False
                break

        if not ok:
            blowups += 1
            continue

        for h in Hs:
            xh, vh = traj[h - 1]
            sth = get_state_any(ds, i0 + h)
            xh_gt = _to_tensor3(sth["x"], device).view(1, 3)
            vh_gt = _to_tensor3(sth["v"], device).view(1, 3)

            pos_l2 = torch.norm(xh - xh_gt, dim=-1).mean().item()
            vel_l2 = torch.norm(vh - vh_gt, dim=-1).mean().item()

            sum_pos[h] += pos_l2
            sum_vel[h] += vel_l2
            counts[h] += 1

    for h in Hs:
        out[f"pos_l2_mean@{h}"] = sum_pos[h] / max(1, counts[h])
        out[f"vel_l2_mean@{h}"] = sum_vel[h] / max(1, counts[h])
        out[f"count@{h}"] = int(counts[h])

    out["blowup_rate@Hmax"] = float(blowups) / max(1, len(starts))
    out["Hmax"] = int(Hmax)
    out["blowup_vel_thresh"] = float(blowup_vel_thresh)
    out["blowup_pos_thresh"] = float(blowup_pos_thresh)
    out["teacher_force_b3"] = bool(teacher_force_b3)
    return out


def _apply_kernel_scales_if_requested(world, args):
    # Only PhysicsKAN world model has dyn.set_kernel_scales
    if (args.kernel_d0 is None) and (args.kernel_v0 is None) and \
       (args.kernel_d_clip is None) and (args.kernel_v_clip is None):
        return

    if hasattr(world, "dyn") and hasattr(world.dyn, "set_kernel_scales"):
        kw = {}
        if args.kernel_d0 is not None:
            kw["d0"] = float(args.kernel_d0)
        if args.kernel_v0 is not None:
            kw["v0"] = float(args.kernel_v0)
        if args.kernel_d_clip is not None:
            kw["d_clip"] = float(args.kernel_d_clip)
        if args.kernel_v_clip is not None:
            kw["v_clip"] = float(args.kernel_v_clip)

        world.dyn.set_kernel_scales(**kw)
        print("[eval] Applied kernel scales to PhysicsKAN:", kw)


def load_model(ckpt_path: str, kind: str, z_dim: int = 2, res_max: float = 0.5,
               thrust_max: float = 25.0, lat_max: float = 15.0, enable_lateral: bool = True):
    device = torch.device("cpu")

    if kind == "physics":
        vision = DinoVisionEncoder(z_dim=z_dim)
        world = DroneWorldModel(z_dim=z_dim, res_max=res_max, thrust_max=thrust_max, lat_max=lat_max,
                                enable_lateral=enable_lateral)
    elif kind == "baseline_mlp":
        vision = DinoVisionEncoder(z_dim=z_dim)
        world = BlackBoxMLP(z_dim=z_dim)
    elif kind == "baseline_kan":
        vision = DinoVisionEncoder(z_dim=z_dim)
        world = BlackBoxKAN(z_dim=z_dim)
    else:
        raise ValueError(f"Unknown kind: {kind}")

    ckpt = torch.load(ckpt_path, map_location=device)
    if "vision" in ckpt:
        vision.load_state_dict(ckpt["vision"], strict=False)
    if "world" in ckpt:
        world.load_state_dict(ckpt["world"], strict=False)
    elif "dyn" in ckpt:
        world.load_state_dict(ckpt["dyn"], strict=False)

    return vision, world


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_physics", type=str, required=True)
    ap.add_argument("--ckpt_baseline_mlp", type=str, required=True)
    ap.add_argument("--ckpt_baseline_kan", type=str, required=True)

    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--horizon_k", type=int, default=10)
    ap.add_argument("--test_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizons", type=str, default="5,10,20,50")
    ap.add_argument("--max_starts", type=int, default=2000)

    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--num_workers", type=int, default=0)

    ap.add_argument("--cache_z", action="store_true")
    ap.add_argument("--z_cache_no_images", action="store_true", help="use zero z_cache (skip image IO) for rollout")
    ap.add_argument("--no_cache_z", action="store_true")
    ap.add_argument("--z_cache_batch", type=int, default=128)

    ap.add_argument("--teacher_force_b3", action="store_true", help="rollout uses b3_t each step (recommended)")
    ap.add_argument("--no_teacher_force_b3", action="store_true", help="disable b3 teacher forcing")

    ap.add_argument("--out_dir", type=str, default="results_eval")
    ap.add_argument("--plot_dir", type=str, default="plots")
    ap.add_argument("--no_plots", action="store_true")

    ap.add_argument("--blowup_vel_thresh", type=float, default=50.0)
    ap.add_argument("--blowup_pos_thresh", type=float, default=200.0)

    # PhysicsKAN construction args (should match training defaults)
    ap.add_argument("--res_max", type=float, default=0.5)
    ap.add_argument("--thrust_max", type=float, default=25.0)
    ap.add_argument("--lat_max", type=float, default=15.0)
    ap.add_argument("--disable_lateral", action="store_true")

    # Step C: optionally apply kernel scales at eval-time (use the same values as training)
    ap.add_argument("--kernel_d0", type=float, default=None)
    ap.add_argument("--kernel_v0", type=float, default=None)
    ap.add_argument("--kernel_d_clip", type=float, default=None)
    ap.add_argument("--kernel_v_clip", type=float, default=None)

    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    horizons = sorted([int(x) for x in args.horizons.split(",") if x.strip()])

    os.makedirs(args.out_dir, exist_ok=True)

    # IMPORTANT: return_imu=True and (dataset should be configured to output linear accel in world)
    ds = UzhFpvDataset(root_dir=args.data_root, return_context=True, horizon_k=args.horizon_k, return_imu=True)
    _, ds_test = make_split(ds, test_ratio=args.test_ratio, seed=args.seed)
    test_loader = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    enable_lateral = (not args.disable_lateral)

    vision_p, world_p = load_model(args.ckpt_physics, "physics", z_dim=2,
                                   res_max=args.res_max, thrust_max=args.thrust_max,
                                   lat_max=args.lat_max, enable_lateral=enable_lateral)
    vision_mlp, world_mlp = load_model(args.ckpt_baseline_mlp, "baseline_mlp", z_dim=2)
    vision_kan, world_kan = load_model(args.ckpt_baseline_kan, "baseline_kan", z_dim=2)

    # Apply kernel scales to PhysicsKAN if provided
    _apply_kernel_scales_if_requested(world_p, args)

    vision_p.to(device).eval()
    world_p.to(device).eval()
    vision_mlp.to(device).eval()
    world_mlp.to(device).eval()
    vision_kan.to(device).eval()
    world_kan.to(device).eval()

    one_step = {
        "PhysicsKAN": eval_one_step(test_loader, vision_p, world_p, device),
        "Baseline_MLP": eval_one_step(test_loader, vision_mlp, world_mlp, device),
        "Baseline_KAN": eval_one_step(test_loader, vision_kan, world_kan, device),
    }

    use_cache = args.cache_z and (not args.no_cache_z)
    z_cache_p = z_cache_mlp = z_cache_kan = None
    if use_cache and (not args.z_cache_no_images):
        print(f"[eval] Precomputing z_cache (N={len(ds)}) ...")
        z_cache_p = precompute_z_cache(ds, vision_p, device, batch_size=args.z_cache_batch, num_workers=args.num_workers)
        z_cache_mlp = precompute_z_cache(ds, vision_mlp, device, batch_size=args.z_cache_batch, num_workers=args.num_workers)
        z_cache_kan = precompute_z_cache(ds, vision_kan, device, batch_size=args.z_cache_batch, num_workers=args.num_workers)
        print(f"[eval] z_cache shapes: P={tuple(z_cache_p.shape)} MLP={tuple(z_cache_mlp.shape)} KAN={tuple(z_cache_kan.shape)}")

    teacher_force_b3 = True
    if args.no_teacher_force_b3:
        teacher_force_b3 = False
    if args.teacher_force_b3:
        teacher_force_b3 = True

    multi = {}
    multi["PhysicsKAN"] = eval_multi_horizon(
        ds, vision_p, world_p, device,
        horizons=tuple(horizons),
        max_starts=args.max_starts,
        z_cache=z_cache_p if use_cache else None,
        z_cache_no_images=args.z_cache_no_images if use_cache else False,
        blowup_vel_thresh=args.blowup_vel_thresh,
        blowup_pos_thresh=args.blowup_pos_thresh,
        teacher_force_b3=teacher_force_b3,
    )
    multi["Baseline_MLP"] = eval_multi_horizon(
        ds, vision_mlp, world_mlp, device,
        horizons=tuple(horizons),
        max_starts=args.max_starts,
        z_cache=z_cache_mlp if use_cache else None,
        z_cache_no_images=args.z_cache_no_images if use_cache else False,
        blowup_vel_thresh=args.blowup_vel_thresh,
        blowup_pos_thresh=args.blowup_pos_thresh,
        teacher_force_b3=teacher_force_b3,
    )
    multi["Baseline_KAN"] = eval_multi_horizon(
        ds, vision_kan, world_kan, device,
        horizons=tuple(horizons),
        max_starts=args.max_starts,
        z_cache=z_cache_kan if use_cache else None,
        z_cache_no_images=args.z_cache_no_images if use_cache else False,
        blowup_vel_thresh=args.blowup_vel_thresh,
        blowup_pos_thresh=args.blowup_pos_thresh,
        teacher_force_b3=teacher_force_b3,
    )

    print("\n=== One-step (test split) ===")
    for k, v in one_step.items():
        print(f"{k}:", v)

    print("\n=== Multi-horizon rollout (mean L2) ===")
    for k, v in multi.items():
        print(f"{k}:", v)

    out_json = {"one_step": one_step, "multi_horizon": multi, "horizons": horizons, "args": vars(args)}
    out_path = os.path.join(args.out_dir, "eval_summary.json")
    with open(out_path, "w") as f:
        json.dump(out_json, f, indent=2)
    print("Saved:", out_path)

    if not args.no_plots:
        plot_dir = os.path.join(args.out_dir, args.plot_dir)
        plot_comparison(one_step, multi, plot_dir)
        print("Saved plots to:", plot_dir)


if __name__ == "__main__":
    main()

