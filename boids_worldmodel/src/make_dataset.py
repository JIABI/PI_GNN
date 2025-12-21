import os

import json

import numpy as np

from tqdm import tqdm

from boids_sim import simulate_boids

from render_boids import render_global_frame, crop_agent_view


def generate_dataset(

        out_dir: str,

        split: str,

        n_scenes: int,

        n_agents: int = 16,

        steps: int = 200,

        image_size: int = 128,

        crop_size: int = 48,

        action_set: str = "turn",

        seed0: int = 0,

):
    os.makedirs(out_dir, exist_ok=True)

    meta = {

        "split": split,

        "n_scenes": n_scenes,

        "n_agents": n_agents,

        "steps": steps,

        "image_size": image_size,

        "crop_size": crop_size,

        "action_set": action_set,

    }

    with open(os.path.join(out_dir, f"{split}_meta.json"), "w") as f:

        json.dump(meta, f, indent=2)

    for s in tqdm(range(n_scenes), desc=f"gen {split}"):

        sim = simulate_boids(

            seed=seed0 + s,

            n_agents=n_agents,

            steps=steps,

            action_set=action_set,

        )

        p = sim["p"]  # [T,N,2]

        v = sim["v"]  # [T,N,2]

        a = sim["a"]  # [T,N]

        # render per time: global image + agent crops

        # store crops as uint8 [T,N,3,crop,crop]

        crops = np.zeros((steps, n_agents, 3, crop_size, crop_size), dtype=np.uint8)

        for t in range(steps):

            img = render_global_frame(p[t], v[t], H=image_size, W=image_size)

            for i in range(n_agents):
                patch = crop_agent_view(img, p[t, i], crop=crop_size)

                arr = np.asarray(patch, dtype=np.uint8)  # [crop,crop,3]

                crops[t, i] = np.transpose(arr, (2, 0, 1))

        np.savez_compressed(

            os.path.join(out_dir, f"{split}_{s:05d}.npz"),

            p=p.astype(np.float32),

            v=v.astype(np.float32),

            a=a.astype(np.int64),

            crops=crops,

        )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()

    ap.add_argument("--out_dir", type=str, default="data/boids")

    ap.add_argument("--n_agents", type=int, default=16)

    ap.add_argument("--steps", type=int, default=200)

    ap.add_argument("--train_scenes", type=int, default=2000)

    ap.add_argument("--val_scenes", type=int, default=200)

    ap.add_argument("--test_scenes", type=int, default=200)

    ap.add_argument("--image_size", type=int, default=128)

    ap.add_argument("--crop_size", type=int, default=48)

    ap.add_argument("--action_set", type=str, default="turn")

    ap.add_argument("--seed0", type=int, default=0)

    args = ap.parse_args()

    generate_dataset(args.out_dir, "train", args.train_scenes, args.n_agents, args.steps,

                     args.image_size, args.crop_size, args.action_set, args.seed0)

    generate_dataset(args.out_dir, "val", args.val_scenes, args.n_agents, args.steps,

                     args.image_size, args.crop_size, args.action_set, args.seed0 + 10_000)

    generate_dataset(args.out_dir, "test", args.test_scenes, args.n_agents, args.steps,

                     args.image_size, args.crop_size, args.action_set, args.seed0 + 20_000)

