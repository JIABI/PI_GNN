import os

import glob

import numpy as np
from torch.utils.data import Dataset
import torch

import torch.nn as nn


class SmallCNN(nn.Module):

    def __init__(self, out_dim: int = 64):
        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(3, 32, 5, stride=2, padding=2),

            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),

            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),

            nn.ReLU(inplace=True),

            nn.Conv2d(128, 128, 3, stride=2, padding=1),

            nn.ReLU(inplace=True),

        )

        # 输入 crop_size=48 时，经过 stride=2 四次：48 -> 24 -> 12 -> 6 -> 3

        self.head = nn.Sequential(

            nn.Linear(128 * 3 * 3, 256),

            nn.ReLU(inplace=True),

            nn.Linear(256, out_dim),

        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,3,H,W], 默认 H=W=48

        h = self.conv(x)

        h = h.flatten(1)

        return self.head(h)


def build_vision(backbone: str, out_dim: int) -> nn.Module:
    """

    Factory for vision backbone.

    backbone:

      - "smallcnn" (default, fully local, no external weights)

      - "dinov2"   (optional; requires weights availability)

    """

    b = backbone.lower()

    if b in ("smallcnn", "cnn"):
        return SmallCNN(out_dim=out_dim)

    if b == "dinov2":

        # 可选：如果你环境里没有 dinov2 权重/网络不可用，会报错

        try:

            import torch.hub

            model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")

            # freeze by default

            for p in model.parameters():
                p.requires_grad = False

            # dinov2_vits14 embedding dim = 384

            proj = nn.Linear(384, out_dim)

            return nn.Sequential(model, proj)

        except Exception as e:

            raise RuntimeError(

                "DINOv2 requested but could not be loaded. "

                "Use --vision_backbone smallcnn or ensure dinov2 weights are available."

            ) from e

    raise ValueError(f"Unknown vision backbone: {backbone}")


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

