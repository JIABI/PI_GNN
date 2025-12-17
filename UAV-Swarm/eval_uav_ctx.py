import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset, DataLoader

import matplotlib.pyplot as plt

from dataset import UzhFpvDataset
from vision import DinoVisionEncoder
from solver import InnerLoopSolver
from physics_kan import DroneWorldModel, BlackBoxMLP, BlackBoxKAN


def cosine(a, b, eps=1e-8):
    # a,b: [...,3]
    an = torch.norm(a, dim=-1, keepdim=True)
    bn = torch.norm(b, dim=-1, keepdim=True)
    return (a * b).sum(dim=-1, keepdim=True) / (an * bn + eps)  # [...,1]


@torch.no_grad()
def load_model(ckpt_path: str, model_kind: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    vision = DinoVisionEncoder(z_dim=2)
    vision.load_state_dict(ckpt["vision"], strict=True)

    if model_kind == "physics":
        world = DroneWorldModel(z_dim=2)
        world.load_state_dict(ckpt["world"], strict=True)
    elif model_kind == "baseline_mlp":
        world = BlackBoxMLP(z_dim=2)
        world.load_state_dict(ckpt["world"], strict=True)
    elif model_kind == "basic_kan":
        world = BlackBoxKAN(z_dim=2)
        world.load_state_dict(ckpt["world"], strict=True)
    else:
        raise ValueError(model_kind)

    return vision, world


def make_split(dataset, test_ratio=0.2, seed=0):
    n = len(dataset)
    n_test = int(math.ceil(n * test_ratio))
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    test_idx = idx[:n_test].tolist()
    train_idx = idx[n_test:].tolist()
    return Subset(dataset, train_idx), Subset(dataset, test_idx)


@torch.no_grad()
def eval_one_step(loader, vision, world, device, model_kind: str) -> Dict[str, float]:
    mse = nn.MSELoss(reduction="mean")

    tot_pos = 0.0
    tot_vel = 0.0
    tot = 0.0
    n = 0

    for imgs, x, v, x_next, v_next, dt, x_tgt, b3 in loader:
        imgs = imgs.to(device, non_blocking=True)
        x = x.to(device, non_blocking=True)
        v = v.to(device, non_blocking=True)
        x_next = x_next.to(device, non_blocking=True)
        v_next = v_next.to(device, non_blocking=True)
        dt = dt.to(device, non_blocking=True)
        x_tgt = x_tgt.to(device, non_blocking=True)
        b3 = b3.to(device, non_blocking=True)

        dt_ = dt.unsqueeze(-1) if dt.dim() == 1 else dt  # [B,1]
        z = vision(imgs)

        if model_kind == "physics":
            a_pred, w_pred, a_res, a_phy = world(x.unsqueeze(1), v.unsqueeze(1), z, x_tgt, b3)
            a = a_pred.squeeze(1)
        else:
            a = world(x.unsqueeze(1), v.unsqueeze(1), z, x_tgt, b3).squeeze(1)

        v_pred = v + a * dt_
        x_pred = x + v_pred * dt_

        loss_pos = mse(x_pred, x_next)
        loss_vel = mse(v_pred, v_next)
        loss = loss_pos + loss_vel

        tot_pos += float(loss_pos.item())
        tot_vel += float(loss_vel.item())
        tot += float(loss.item())
        n += 1

    return {
        "pos_mse": tot_pos / max(1, n),
        "vel_mse": tot_vel / max(1, n),
        "traj_mse": tot / max(1, n),
    }


@torch.no_grad()
def eval_structure_and_collect(
    loader,
    vision,
    world,
    device,
    out_limit: int = 20000,
) -> Dict[str, object]:
    """
    Physics-only:
      - w2/w3 error vs closed-form w_star
      - cancellation cos(a_phy, a_res)
      - magnitude stats
      - collect w_pred (at least indices 2,3,5,6,7 if present)
      - collect timeseries samples (first N points)
    """
    solver = InnerLoopSolver(device=device)
    mse = nn.MSELoss(reduction="mean")

    tot_w23 = 0.0
    n = 0

    # collect arrays for plots
    cos_list = []
    aphy_norm = []
    ares_norm = []
    apred_norm = []

    w2_list, w3_list = [], []
    w2s_list, w3s_list = [], []
    # v5 control weights (if model outputs them)
    w5_list, w6_list, w7_list = [], [], []

    for imgs, x, v, x_next, v_next, dt, x_tgt, b3 in loader:
        imgs = imgs.to(device, non_blocking=True)
        x = x.to(device, non_blocking=True)
        v = v.to(device, non_blocking=True)
        v_next = v_next.to(device, non_blocking=True)
        dt = dt.to(device, non_blocking=True)
        x_tgt = x_tgt.to(device, non_blocking=True)
        b3 = b3.to(device, non_blocking=True)

        dt_ = dt.unsqueeze(-1) if dt.dim() == 1 else dt  # [B,1]
        z = vision(imgs)

        a_pred, w_pred, a_res, a_phy = world(x.unsqueeze(1), v.unsqueeze(1), z, x_tgt, b3)

        # target accel from GT velocity
        a_target = (v_next - v) / dt_
        a_target = torch.clamp(a_target, -50.0, 50.0)

        # build same b2 (drag) and b3g (ground) as train
        v_b = v.unsqueeze(1)  # [B,1,3]
        v_norm = torch.norm(v_b, dim=-1, keepdim=True).clamp_min(0.2)
        v_dir = v_b / v_norm
        z_hat = torch.tensor([0., 0., 1.], device=device, dtype=x.dtype).view(1, 1, 3)

        v2 = (torch.norm(v_b, dim=-1, keepdim=True) ** 2)     # [B,1,1]
        h = x.unsqueeze(1)[:, :, 2:3]                          # [B,1,1]
        den = torch.nn.functional.softplus(h + 0.5) + 0.05
        gk = 1.0 / den                                         # [B,1,1]

        b2 = v2 * (-v_dir)                                     # drag basis
        b3g = gk * z_hat                                       # ground basis

        w_star = solver.solve_w_star(
            b2=b2, b3=b3g,
            a_target=a_target.unsqueeze(1),
            w2_max=20.0, w3_max=20.0
        )

        loss_w23 = mse(w_pred[:, :, 2:4], w_star[:, :, 2:4])
        tot_w23 += float(loss_w23.item())
        n += 1

        # collect
        # cos
        cos_pr = cosine(a_phy.squeeze(1), a_res.squeeze(1)).squeeze(-1)  # [B]
        cos_list.append(cos_pr.detach().cpu().numpy())

        # norms
        aphy_norm.append(torch.norm(a_phy.squeeze(1), dim=-1).detach().cpu().numpy())
        ares_norm.append(torch.norm(a_res.squeeze(1), dim=-1).detach().cpu().numpy())
        apred_norm.append(torch.norm(a_pred.squeeze(1), dim=-1).detach().cpu().numpy())

        # w2/w3
        w2_list.append(w_pred[:, 0, 2].detach().cpu().numpy())
        w3_list.append(w_pred[:, 0, 3].detach().cpu().numpy())
        w2s_list.append(w_star[:, 0, 2].detach().cpu().numpy())
        w3s_list.append(w_star[:, 0, 3].detach().cpu().numpy())

        # v5 weights w5/w6/w7 might exist; handle gracefully
        if w_pred.shape[-1] >= 8:
            w5_list.append(w_pred[:, 0, 5].detach().cpu().numpy())
            w6_list.append(w_pred[:, 0, 6].detach().cpu().numpy())
            w7_list.append(w_pred[:, 0, 7].detach().cpu().numpy())

        # stop collecting if too many
        if sum(len(x) for x in cos_list) >= out_limit:
            break

    cos_all = np.concatenate(cos_list, axis=0) if len(cos_list) else np.array([])
    aphy_all = np.concatenate(aphy_norm, axis=0) if len(aphy_norm) else np.array([])
    ares_all = np.concatenate(ares_norm, axis=0) if len(ares_norm) else np.array([])
    apred_all = np.concatenate(apred_norm, axis=0) if len(apred_norm) else np.array([])

    w2_all = np.concatenate(w2_list, axis=0) if len(w2_list) else np.array([])
    w3_all = np.concatenate(w3_list, axis=0) if len(w3_list) else np.array([])
    w2s_all = np.concatenate(w2s_list, axis=0) if len(w2s_list) else np.array([])
    w3s_all = np.concatenate(w3s_list, axis=0) if len(w3s_list) else np.array([])

    w5_all = np.concatenate(w5_list, axis=0) if len(w5_list) else None
    w6_all = np.concatenate(w6_list, axis=0) if len(w6_list) else None
    w7_all = np.concatenate(w7_list, axis=0) if len(w7_list) else None

    # summary stats
    def stat(x):
        if x is None or len(x) == 0:
            return None
        return dict(mean=float(np.mean(x)), std=float(np.std(x)), p10=float(np.percentile(x, 10)), p50=float(np.percentile(x, 50)), p90=float(np.percentile(x, 90)))

    summary = {
        "w23_mse": tot_w23 / max(1, n),
        "cos_phy_res_mean": float(np.mean(cos_all)) if len(cos_all) else float("nan"),
        "cos_stats": stat(cos_all),
        "aphy_norm_stats": stat(aphy_all),
        "ares_norm_stats": stat(ares_all),
        "apred_norm_stats": stat(apred_all),
        "w2_stats": stat(w2_all),
        "w3_stats": stat(w3_all),
        "w5_stats": stat(w5_all) if w5_all is not None else None,
        "w6_stats": stat(w6_all) if w6_all is not None else None,
        "w7_stats": stat(w7_all) if w7_all is not None else None,
    }

    arrays = {
        "cos": cos_all,
        "aphy_norm": aphy_all,
        "ares_norm": ares_all,
        "apred_norm": apred_all,
        "w2": w2_all,
        "w3": w3_all,
        "w2_star": w2s_all,
        "w3_star": w3s_all,
    }
    if w5_all is not None:
        arrays["w5"] = w5_all
        arrays["w6"] = w6_all
        arrays["w7"] = w7_all

    return {"summary": summary, "arrays": arrays}


@torch.no_grad()
def precompute_z_cache(ds_full, vision, device, batch_size=128, num_workers=0, pin_memory=False) -> torch.Tensor:
    """
    Precompute z for every frame in ds_full to accelerate multi-horizon rollouts.
    Returns z_cache: [N, z_dim] on CPU (float32).
    """
    loader = DataLoader(ds_full, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    zs = []
    vision.eval()
    for batch in loader:
        imgs = batch[0].to(device, non_blocking=True)
        z = vision(imgs).detach().cpu()
        zs.append(z)
    return torch.cat(zs, dim=0)


@torch.no_grad()
def eval_multi_horizon(
    ds_full,
    vision,
    world,
    device,
    model_kind: str,
    horizons=(5, 10, 20, 50),
    max_starts=2000,
    z_cache: torch.Tensor = None,
) -> Dict[str, float]:
    """
    Sequential rollout over contiguous frames using exogenous inputs (x_tgt, b3, dt).
    If z_cache is provided, it uses cached z instead of running vision each step.
    """
    horizons = sorted(list(horizons))
    Hmax = max(horizons)

    n_steps = len(ds_full)
    starts = np.linspace(
        0, max(0, n_steps - Hmax - 1),
        num=min(max_starts, max(1, n_steps - Hmax - 1)),
        dtype=int
    )

    sum_pos = {h: 0.0 for h in horizons}
    sum_vel = {h: 0.0 for h in horizons}
    cnt = {h: 0 for h in horizons}

    vision.eval()
    world.eval()

    for i0 in starts:
        # initial state from dataset
        _, x0, v0, *_rest = ds_full[i0]
        x_hat = x0.to(device).view(1, 3)
        v_hat = v0.to(device).view(1, 3)

        for t in range(Hmax):
            # exogenous inputs at step i0+t
            img, _x_gt, _v_gt, _x_next, _v_next, dt, x_tgt, b3 = ds_full[i0 + t]
            dt_ = torch.tensor([float(dt)], device=device).view(1, 1)
            x_tgt = x_tgt.to(device).view(1, 3)
            b3 = b3.to(device).view(1, 3)

            if z_cache is not None:
                z = z_cache[i0 + t].to(device).view(1, -1)
            else:
                imgs = img.unsqueeze(0).to(device)
                z = vision(imgs)

            if model_kind == "physics":
                a_pred, w_pred, a_res, a_phy = world(x_hat.view(1, 1, 3), v_hat.view(1, 1, 3), z, x_tgt, b3)
                a = a_pred.squeeze(1)
            else:
                a = world(x_hat.view(1, 1, 3), v_hat.view(1, 1, 3), z, x_tgt, b3).squeeze(1)

            v_hat = v_hat + a * dt_
            x_hat = x_hat + v_hat * dt_

            step = t + 1
            if step in horizons:
                _img2, x_gt, v_gt, *_ = ds_full[i0 + step]
                x_gt = x_gt.to(device).view(1, 3)
                v_gt = v_gt.to(device).view(1, 3)

                pos_err = torch.norm(x_hat - x_gt, dim=-1).item()
                vel_err = torch.norm(v_hat - v_gt, dim=-1).item()

                sum_pos[step] += pos_err
                sum_vel[step] += vel_err
                cnt[step] += 1

    out = {}
    for h in horizons:
        out[f"pos_l2_mean@{h}"] = sum_pos[h] / max(1, cnt[h])
        out[f"vel_l2_mean@{h}"] = sum_vel[h] / max(1, cnt[h])
        out[f"count@{h}"] = cnt[h]
    return out


def _save_json(path: str, obj: Dict):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def _hist_save(x: np.ndarray, title: str, xlabel: str, out_png: str, bins=80):
    plt.figure()
    plt.hist(x, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def _scatter_save(x: np.ndarray, y: np.ndarray, title: str, xlabel: str, ylabel: str, out_png: str, max_points=30000):
    if len(x) > max_points:
        idx = np.random.default_rng(0).choice(len(x), size=max_points, replace=False)
        x = x[idx]
        y = y[idx]
    plt.figure()
    plt.scatter(x, y, s=3, alpha=0.5)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def _timeseries_save(x: np.ndarray, title: str, ylabel: str, out_png: str, max_len=3000):
    x = x[:max_len]
    plt.figure()
    plt.plot(np.arange(len(x)), x)
    plt.title(title)
    plt.xlabel("sample index")
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def _rollout_curve_plot(mh_p: Dict[str, float], mh_b: Dict[str, float], horizons: List[int], out_dir: str):
    Hs = horizons
    pos_p = [mh_p.get(f"pos_l2_mean@{h}", float("nan")) for h in Hs]
    pos_b = [mh_b.get(f"pos_l2_mean@{h}", float("nan")) for h in Hs]
    vel_p = [mh_p.get(f"vel_l2_mean@{h}", float("nan")) for h in Hs]
    vel_b = [mh_b.get(f"vel_l2_mean@{h}", float("nan")) for h in Hs]

    plt.figure()
    plt.plot(Hs, pos_p, marker="o", label="PhysicsKAN")
    plt.plot(Hs, pos_b, marker="o", label="Baseline")
    plt.title("Multi-horizon rollout: position L2 mean")
    plt.xlabel("horizon (steps)")
    plt.ylabel("pos L2 mean")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_rollout_pos.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(Hs, vel_p, marker="o", label="PhysicsKAN")
    plt.plot(Hs, vel_b, marker="o", label="Baseline")
    plt.title("Multi-horizon rollout: velocity L2 mean")
    plt.xlabel("horizon (steps)")
    plt.ylabel("vel L2 mean")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_rollout_vel.png"), dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_physics", type=str, required=True)
    ap.add_argument("--ckpt_baseline", type=str, required=True)
    ap.add_argument("--baseline_kind", type=str, required=True, choices=["baseline_mlp", "basic_kan"])
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--horizon_k", type=int, default=10)
    ap.add_argument("--test_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizons", type=str, default="5,10,20,50")
    ap.add_argument("--max_starts", type=int, default=2000)

    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--num_workers", type=int, default=0)

    # caching + outputs
    ap.add_argument("--cache_z", action="store_true", help="cache z for all frames to speed up rollouts")
    ap.add_argument("--no_cache_z", action="store_true", help="disable z cache even if cache_z default is desired")
    ap.add_argument("--z_cache_batch", type=int, default=128)
    ap.add_argument("--out_dir", type=str, default="eval_outputs")
    ap.add_argument("--collect_limit", type=int, default=20000, help="max number of samples collected for structure plots")
    ap.add_argument("--ts_len", type=int, default=3000, help="max length for timeseries plots")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    horizons = sorted(horizons)

    os.makedirs(args.out_dir, exist_ok=True)

    # dataset + split
    ds = UzhFpvDataset(root_dir=args.data_root, return_context=True, horizon_k=args.horizon_k)
    _, ds_test = make_split(ds, test_ratio=args.test_ratio, seed=args.seed)

    test_loader = DataLoader(
        ds_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
    )

    # load models
    vision_p, world_p = load_model(args.ckpt_physics, "physics")
    vision_b, world_b = load_model(args.ckpt_baseline, args.baseline_kind)

    vision_p.to(device).eval()
    world_p.to(device).eval()
    vision_b.to(device).eval()
    world_b.to(device).eval()

    # one-step
    one_p = eval_one_step(test_loader, vision_p, world_p, device, "physics")
    one_b = eval_one_step(test_loader, vision_b, world_b, device, args.baseline_kind)

    # structure + collect
    struct_pack = eval_structure_and_collect(test_loader, vision_p, world_p, device, out_limit=args.collect_limit)
    struct_p = struct_pack["summary"]
    struct_arr = struct_pack["arrays"]

    # z cache (for full ds, because rollout uses ds indices)
    use_cache = True
    if args.no_cache_z:
        use_cache = False
    if args.cache_z:
        use_cache = True

    z_cache = None
    if use_cache:
        print(f"[eval] Precomputing z cache for full dataset (N={len(ds)}) ...")
        z_cache = precompute_z_cache(
            ds_full=ds,
            vision=vision_p,  # use same encoder as physics for cache; baseline uses same DINO family anyway
            device=device,
            batch_size=args.z_cache_batch,
            num_workers=args.num_workers,
            pin_memory=False,
        )
        print(f"[eval] z_cache shape: {tuple(z_cache.shape)}")

    # multi-horizon
    mh_p = eval_multi_horizon(ds, vision_p, world_p, device, "physics", horizons=tuple(horizons), max_starts=args.max_starts, z_cache=z_cache)
    mh_b = eval_multi_horizon(ds, vision_b, world_b, device, args.baseline_kind, horizons=tuple(horizons), max_starts=args.max_starts, z_cache=z_cache)

    # print summary
    print("\n=== One-step (test split) ===")
    print("PhysicsKAN:", one_p)
    print("Baseline  :", one_b)

    print("\n=== Multi-horizon rollout (mean L2) ===")
    print("PhysicsKAN:", mh_p)
    print("Baseline  :", mh_b)

    print("\n=== Structure (PhysicsKAN only) ===")
    print(struct_p)

    # save numeric outputs
    out_json = {
        "one_step_physics": one_p,
        "one_step_baseline": one_b,
        "multi_horizon_physics": mh_p,
        "multi_horizon_baseline": mh_b,
        "structure_physics": struct_p,
        "horizons": horizons,
        "max_starts": args.max_starts,
        "horizon_k": args.horizon_k,
        "ckpt_physics": args.ckpt_physics,
        "ckpt_baseline": args.ckpt_baseline,
        "baseline_kind": args.baseline_kind,
    }
    _save_json(os.path.join(args.out_dir, "metrics.json"), out_json)

    np.savez(
        os.path.join(args.out_dir, "structure_arrays.npz"),
        **{k: v for k, v in struct_arr.items() if v is not None},
    )

    # plots
    _rollout_curve_plot(mh_p, mh_b, horizons, args.out_dir)

    if struct_arr.get("cos") is not None and len(struct_arr["cos"]) > 0:
        _hist_save(struct_arr["cos"], "cos(a_phy, a_res)", "cosine", os.path.join(args.out_dir, "fig_cos_hist.png"))
        _timeseries_save(struct_arr["cos"], "cos(a_phy, a_res) timeseries", "cosine", os.path.join(args.out_dir, "fig_cos_ts.png"), max_len=args.ts_len)

    if struct_arr.get("aphy_norm") is not None and len(struct_arr["aphy_norm"]) > 0:
        _hist_save(struct_arr["aphy_norm"], "|a_phy|", "norm", os.path.join(args.out_dir, "fig_aphy_norm_hist.png"))
    if struct_arr.get("ares_norm") is not None and len(struct_arr["ares_norm"]) > 0:
        _hist_save(struct_arr["ares_norm"], "|a_res|", "norm", os.path.join(args.out_dir, "fig_ares_norm_hist.png"))
    if struct_arr.get("apred_norm") is not None and len(struct_arr["apred_norm"]) > 0:
        _hist_save(struct_arr["apred_norm"], "|a_pred|", "norm", os.path.join(args.out_dir, "fig_apred_norm_hist.png"))

    # w2/w3 vs w_star scatter
    if struct_arr.get("w2") is not None and len(struct_arr["w2"]) > 0:
        _scatter_save(struct_arr["w2_star"], struct_arr["w2"], "w2: w_star vs w_pred", "w2_star", "w2_pred", os.path.join(args.out_dir, "fig_w2_scatter.png"))
    if struct_arr.get("w3") is not None and len(struct_arr["w3"]) > 0:
        _scatter_save(struct_arr["w3_star"], struct_arr["w3"], "w3: w_star vs w_pred", "w3_star", "w3_pred", os.path.join(args.out_dir, "fig_w3_scatter.png"))

    # v5 control weights plots if present
    if "w5" in struct_arr:
        _hist_save(struct_arr["w5"], "w5 (thrust weight) distribution", "w5", os.path.join(args.out_dir, "fig_w5_hist.png"))
        _timeseries_save(struct_arr["w5"], "w5 timeseries", "w5", os.path.join(args.out_dir, "fig_w5_ts.png"), max_len=args.ts_len)
    if "w6" in struct_arr:
        _hist_save(struct_arr["w6"], "w6 (lateral e1) distribution", "w6", os.path.join(args.out_dir, "fig_w6_hist.png"))
        _timeseries_save(struct_arr["w6"], "w6 timeseries", "w6", os.path.join(args.out_dir, "fig_w6_ts.png"), max_len=args.ts_len)
    if "w7" in struct_arr:
        _hist_save(struct_arr["w7"], "w7 (lateral e2) distribution", "w7", os.path.join(args.out_dir, "fig_w7_hist.png"))
        _timeseries_save(struct_arr["w7"], "w7 timeseries", "w7", os.path.join(args.out_dir, "fig_w7_ts.png"), max_len=args.ts_len)

    print(f"\nSaved outputs to: {args.out_dir}")
    print("  - metrics.json")
    print("  - structure_arrays.npz")
    print("  - fig_rollout_pos.png / fig_rollout_vel.png")
    print("  - fig_cos_hist.png / fig_cos_ts.png (if collected)")
    print("  - fig_w2_scatter.png / fig_w3_scatter.png")
    print("  - fig_w5/w6/w7_hist.png + ts (if model outputs w5-7)")


if __name__ == "__main__":
    main()
