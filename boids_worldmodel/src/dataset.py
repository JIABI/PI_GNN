import os

import glob

import numpy as np

import torch

from torch.utils.data import Dataset


class BoidsSequenceDataset(Dataset):

    def __init__(self, root: str, split: str, context: int = 1):
        self.root = root

        self.split = split

        self.context = context

        self.files = sorted(glob.glob(os.path.join(root, f"{split}_*.npz")))

        assert len(self.files) > 0, f"No files found in {root} for split={split}"

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        data = np.load(self.files[idx])

        p = data["p"]  # [T,N,2]

        v = data["v"]  # [T,N,2]

        a = data["a"]  # [T,N]

        crops = data["crops"]  # [T,N,3,H,W] uint8

        T, N = a.shape

        # sample a random time t so we can predict t+1

        t = np.random.randint(0, T - 1)

        obs = crops[t].astype(np.float32) / 255.0  # [N,3,H,W]

        state = np.concatenate([p[t], v[t]], axis=-1)  # [N,4]

        action = a[t]  # [N]

        target = np.concatenate([p[t + 1], v[t + 1]], axis=-1)  # [N,4]

        # also keep dt=1 in discrete-time units (can extend if needed)

        return {

            "obs": torch.from_numpy(obs),  # [N,3,H,W]

            "state": torch.from_numpy(state),  # [N,4]

            "action": torch.from_numpy(action),  # [N]

            "target": torch.from_numpy(target),  # [N,4]

        }

