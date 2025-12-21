import numpy as np


def _wrap01(x: np.ndarray) -> np.ndarray:
    # periodic boundary in [0,1)

    return x - np.floor(x)


def _pairwise_deltas(p: np.ndarray) -> np.ndarray:
    # p: [N,2] in [0,1)

    # returns dp_ij = p_j - p_i with periodic minimum image convention

    N = p.shape[0]

    dp = p[None, :, :] - p[:, None, :]

    dp = (dp + 0.5) % 1.0 - 0.5

    return dp  # [N,N,2]


def simulate_boids(

        seed: int,

        n_agents: int = 16,

        steps: int = 200,

        dt: float = 0.05,

        v_max: float = 1.5,

        perception_radius: float = 0.25,

        sep_radius: float = 0.06,

        w_align: float = 0.7,

        w_cohesion: float = 0.4,

        w_separation: float = 1.0,

        noise_std: float = 0.02,

        action_set: str = "turn",  # "turn" or "accel"

):
    """

    Generates a multi-agent continuous dynamics dataset with discrete actions.

    state per agent: (px, py, vx, vy) in periodic [0,1)

    action per agent (discrete):

      - action_set="turn": {0: left, 1: straight, 2: right}

      - action_set="accel": {0: slow, 1: keep, 2: speedup}

    Returns dict with:

      p: [T,N,2], v: [T,N,2], a: [T,N] (int64)

    """

    rng = np.random.default_rng(seed)

    p = rng.random((n_agents, 2), dtype=np.float32)

    v = rng.normal(0, 0.3, size=(n_agents, 2)).astype(np.float32)

    # normalize speed

    speed = np.linalg.norm(v, axis=1, keepdims=True) + 1e-6

    v = v / speed * np.clip(speed, 0.2, 0.6)

    Ps = np.zeros((steps, n_agents, 2), dtype=np.float32)

    Vs = np.zeros((steps, n_agents, 2), dtype=np.float32)

    As = np.zeros((steps, n_agents), dtype=np.int64)

    for t in range(steps):

        Ps[t] = p

        Vs[t] = v

        dp = _pairwise_deltas(p)  # [N,N,2]

        dist = np.linalg.norm(dp, axis=-1)  # [N,N]

        np.fill_diagonal(dist, 1e9)

        neigh = dist < perception_radius

        close = dist < sep_radius

        # alignment: steer towards avg neighbor velocity

        v_avg = np.zeros_like(v)

        # cohesion: steer towards avg neighbor position (relative)

        p_avg = np.zeros_like(p)

        # separation: steer away from close neighbors

        sep = np.zeros_like(p)

        for i in range(n_agents):

            idx = np.where(neigh[i])[0]

            if idx.size > 0:
                v_avg[i] = v[idx].mean(axis=0)

                # average relative position (dp_ij)

                p_avg[i] = dp[i, idx].mean(axis=0)

            idx2 = np.where(close[i])[0]

            if idx2.size > 0:
                # push away (negative of average relative position)

                sep[i] = -dp[i, idx2].mean(axis=0)

        acc = (

                w_align * (v_avg - v)

                + w_cohesion * (p_avg)

                + w_separation * (sep)

        )

        # --- Discrete actions that modulate dynamics ---

        if action_set == "turn":

            # actions affect heading change (left/straight/right)

            # compute current heading angle

            ang = np.arctan2(v[:, 1], v[:, 0]).astype(np.float32)

            # choose actions based on a simple heuristic + randomness

            # e.g., if too close, turn away; else mostly straight

            a = np.ones((n_agents,), dtype=np.int64)  # 1: straight

            for i in range(n_agents):

                if np.any(close[i]):

                    # turn away randomly

                    a[i] = rng.integers(0, 3)

                else:

                    # mostly straight

                    a[i] = 1 if rng.random() < 0.8 else rng.integers(0, 3)

            As[t] = a

            turn = (a - 1).astype(np.float32)  # {-1,0,1}

            dtheta = 1.2 * turn * dt  # turning rate

            c = np.cos(dtheta).astype(np.float32)

            s = np.sin(dtheta).astype(np.float32)

            v_new = np.empty_like(v)

            v_new[:, 0] = c * v[:, 0] - s * v[:, 1]

            v_new[:, 1] = s * v[:, 0] + c * v[:, 1]

            v = v_new

        elif action_set == "accel":

            # actions affect speed scaling (slow/keep/speedup)

            a = np.ones((n_agents,), dtype=np.int64)

            for i in range(n_agents):
                a[i] = 1 if rng.random() < 0.7 else rng.integers(0, 3)

            As[t] = a

            scale = np.array([0.85, 1.0, 1.15], dtype=np.float32)[a]

            v = v * scale[:, None]

        else:

            raise ValueError(f"Unknown action_set={action_set}")

        # integrate (continuous)

        v = v + dt * acc + rng.normal(0, noise_std, size=v.shape).astype(np.float32)

        speed = np.linalg.norm(v, axis=1, keepdims=True) + 1e-6

        v = v / speed * np.minimum(speed, v_max)

        p = _wrap01(p + dt * v)

    return {"p": Ps, "v": Vs, "a": As}

