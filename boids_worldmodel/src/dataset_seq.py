import os

import glob

import numpy as np

import torch

from torch.utils.data import Dataset


class BoidsRolloutDataset(Dataset):
    """

    Loads episode-level npz and returns a window:

      obs:   [T, N, 3, H, W]

      state: [T, N, 4]

      action:[T-1, N]

    """

    def __init__(self, root: str, split: str = "train", window: int = 51, stride: int = 1):

        super().__init__()

        self.split = split

        self.window = int(window)

        self.stride = int(stride)

        split_dir = os.path.join(root, split)

        self.files = sorted(glob.glob(os.path.join(split_dir, "ep_*.npz")))

        assert len(self.files) > 0, f"No episodes found under {split_dir}"

        # build an index of (file_id, start_t)

        self.index = []

        for fi, f in enumerate(self.files):

            data = np.load(f)

            T = data["state"].shape[0]

            data.close()

            max_start = T - self.window

            if max_start < 0:
                continue

            for s in range(0, max_start + 1, self.stride):
                self.index.append((fi, s))

        assert len(self.index) > 0, "No windows. Reduce --window or generate longer episodes."

    def __len__(self):

        return len(self.index)

    def __getitem__(self, idx):

        fi, s = self.index[idx]

        path = self.files[fi]

        data = np.load(path)

        obs = data["obs"][s:s + self.window]  # [T,N,3,H,W]

        state = data["state"][s:s + self.window]  # [T,N,4]

        action = data["action"][s:s + self.window - 1]  # [T-1,N]

        data.close()

        # to torch

        obs = torch.from_numpy(obs).float()

        state = torch.from_numpy(state).float()

        action = torch.from_numpy(action).long()

        return {"obs": obs, "state": state, "action": action}

