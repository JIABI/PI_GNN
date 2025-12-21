import torch

import torch.nn as nn


class StateHead(nn.Module):

    def __init__(self, in_dim: int, hidden: int = 128, out_dim: int = 4):
        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),

            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),

            nn.Linear(hidden, out_dim),

        )

    def forward(self, x):
        return self.net(x)


