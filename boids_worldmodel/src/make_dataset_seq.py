import os

import argparse

import numpy as np


# ------------------------------------------------------------

# Simple Boids simulator (unit box with periodic boundary)

# Actions: 0=straight, 1=turn_left, 2=turn_right (applies small rotation to velocity)

# ------------------------------------------------------------

def minimum_image_np(dp):
    return (dp + 0.5) % 1.0 - 0.5


def rotate(v, angle):
    c, s = np.cos(angle), np.sin(angle)

    R = np.array([[c, -s], [s, c]], dtype=np.float32)

    return v @ R.T


def render_obs(pos, vel, H=48, W=48):
    """

    Lightweight agent-centric 'vision' placeholder:

    returns per-agent RGB crop [N,3,H,W]

    Here we encode:

      - channel 0: gaussian blob at agent position

      - channel 1: vx, channel 2: vy as constant fields

    This is intentionally simple but deterministic and learnable.

    """

    N = pos.shape[0]

    yy, xx = np.meshgrid(np.linspace(0, 1, H, endpoint=False),

                         np.linspace(0, 1, W, endpoint=False), indexing="ij")

    obs = np.zeros((N, 3, H, W), dtype=np.float32)

    for i in range(N):
        dx = minimum_image_np(xx - pos[i, 0])

        dy = minimum_image_np(yy - pos[i, 1])

        d2 = dx * dx + dy * dy

        obs[i, 0] = np.exp(-d2 / (2 * (0.03 ** 2))).astype(np.float32)

        obs[i, 1] = vel[i, 0].astype(np.float32)

        obs[i, 2] = vel[i, 1].astype(np.float32)

    return obs


def step_boids(pos, vel, action,

               dt=0.03,

               perception=0.25,

               w_align=0.8, w_cohes=0.03, w_sep=0.02,

               max_speed=0.8,

               turn_angle=0.25):
    """

    One simulator step.

    pos: [N,2] in [0,1)

    vel: [N,2]

    action: [N] int {0,1,2}

    """

    N = pos.shape[0]

    # action: rotate velocity slightly

    for i in range(N):

        if action[i] == 1:

            vel[i] = rotate(vel[i:i + 1], +turn_angle)[0]

        elif action[i] == 2:

            vel[i] = rotate(vel[i:i + 1], -turn_angle)[0]

    # interaction

    acc = np.zeros_like(vel, dtype=np.float32)

    for i in range(N):

        dp = minimum_image_np(pos - pos[i])  # [N,2]

        dist = np.sqrt((dp ** 2).sum(-1) + 1e-8)

        nbr = (dist < perception) & (dist > 1e-6)

        if np.any(nbr):
            # alignment

            v_mean = vel[nbr].mean(axis=0)

            align = (v_mean - vel[i])

            # cohesion

            p_mean = dp[nbr].mean(axis=0)  # vector toward neighbors in min-image coords

            cohes = p_mean

            # separation (near-field repulsion)

            sep = (-dp[nbr] / (dist[nbr][:, None] ** 2 + 1e-6)).mean(axis=0)

            acc[i] = w_align * align + w_cohes * cohes + w_sep * sep

    vel = vel + dt * acc

    # speed limit

    speed = np.sqrt((vel ** 2).sum(-1) + 1e-8)

    scale = np.minimum(1.0, max_speed / speed)

    vel = vel * scale[:, None]

    pos = (pos + dt * vel) % 1.0

    return pos.astype(np.float32), vel.astype(np.float32)


def simulate_episode(T=200, N=16, H=48, W=48, seed=0):
    rng = np.random.default_rng(seed)

    pos = rng.random((N, 2), dtype=np.float32)

    vel = rng.normal(size=(N, 2)).astype(np.float32)

    # normalize initial vel

    vel = vel / (np.linalg.norm(vel, axis=-1, keepdims=True) + 1e-6) * 0.3

    obs_seq = np.zeros((T, N, 3, H, W), dtype=np.float32)

    state_seq = np.zeros((T, N, 4), dtype=np.float32)

    action_seq = np.zeros((T - 1, N), dtype=np.int64)

    for t in range(T):

        obs_seq[t] = render_obs(pos, vel, H=H, W=W)

        state_seq[t, :, 0:2] = pos

        state_seq[t, :, 2:4] = vel

        if t < T - 1:
            action = rng.integers(0, 3, size=(N,), dtype=np.int64)

            action_seq[t] = action

            pos, vel = step_boids(pos, vel, action)

    return obs_seq, state_seq, action_seq


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--train_eps", type=int, default=2000)

    ap.add_argument("--val_eps", type=int, default=200)

    ap.add_argument("--test_eps", type=int, default=200)

    ap.add_argument("--T", type=int, default=200)

    ap.add_argument("--N", type=int, default=16)

    ap.add_argument("--H", type=int, default=48)

    ap.add_argument("--W", type=int, default=48)

    ap.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    def gen(split, n_eps, seed0):
        split_dir = os.path.join(args.out_dir, split)

        os.makedirs(split_dir, exist_ok=True)

        for e in range(n_eps):
            obs, state, action = simulate_episode(

                T=args.T, N=args.N, H=args.H, W=args.W, seed=seed0 + e

            )

            path = os.path.join(split_dir, f"ep_{e:05d}.npz")

            np.savez_compressed(path, obs=obs, state=state, action=action)

    gen("train", args.train_eps, args.seed + 0)

    gen("val", args.val_eps, args.seed + 100000)

    gen("test", args.test_eps, args.seed + 200000)

    print("[make_dataset_seq] wrote:", args.out_dir)


if __name__ == "__main__":
    main()

