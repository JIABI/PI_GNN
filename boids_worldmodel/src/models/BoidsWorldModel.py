import torch
import torch.nn as nn

from models.vision import build_vision
from models.gnn import MessagePassingGNN
from models.heads import StateHead


class BoidsWorldModel(nn.Module):
    def __init__(self, vision_backbone: str, vision_dim: int, mixer: str, action_vocab: int = 3):
        super().__init__()
        self.vision = build_vision(vision_backbone, out_dim=vision_dim)
        node_dim = vision_dim + 4  # vision + (px,py,vx,vy)

        self.gnn = MessagePassingGNN(
            node_dim=node_dim,
            action_vocab=action_vocab,
            hidden=128,
            msg_dim=128,
            layers=3,
            mixer=mixer,
            k=8,
            kernel_banks=16,
        )
        self.head = StateHead(in_dim=node_dim, hidden=128, out_dim=4)

    def forward(self, obs, state, action):
        """
        obs:   [B,N,3,H,W]
        state: [B,N,4]
        action:[B,N]
        """
        B, N = state.shape[:2]
        z = self.vision(obs.reshape(B * N, *obs.shape[2:]))  # [BN,vision_dim]
        z = z.reshape(B, N, -1)

        x0 = torch.cat([z, state], dim=-1)  # [B,N,node_dim]
        pos = state[..., 0:2]
        vel = state[..., 2:4]

        x = self.gnn(x0, pos=pos, vel=vel, action=action)
        pred = self.head(x)  # [B,N,4]
        return pred