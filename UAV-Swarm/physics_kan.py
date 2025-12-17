import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_unit(x, eps=1e-6):
    return x / (torch.norm(x, dim=-1, keepdim=True) + eps)


def orthonormal_basis_from_b3(b3, eps=1e-6):
    b3u = safe_unit(b3, eps=eps)
    a = torch.tensor([1.0, 0.0, 0.0], device=b3.device, dtype=b3.dtype).view(1, 3).expand_as(b3u)
    parallel = (torch.abs((a * b3u).sum(dim=-1, keepdim=True)) > 0.95).float()
    a2 = torch.tensor([0.0, 1.0, 0.0], device=b3.device, dtype=b3.dtype).view(1, 3).expand_as(b3u)
    a = (1.0 - parallel) * a + parallel * a2

    e1 = safe_unit(torch.cross(b3u, a, dim=-1), eps=eps)
    e2 = safe_unit(torch.cross(b3u, e1, dim=-1), eps=eps)
    return b3u, e1, e2


class TrackKernelBank(nn.Module):
    def __init__(self, ground_eps=0.05):
        super().__init__()
        self.ground_eps = float(ground_eps)

    def forward(self, d_tgt, v, h):
        k = []
        k.append(torch.exp(-1.5 * (d_tgt ** 2)))                      # k0
        k.append(d_tgt)                                               # k1
        k.append(torch.norm(v, dim=-1, keepdim=True) ** 2)            # k2
        den = F.softplus(h + 0.5) + self.ground_eps                   # k3
        k.append(1.0 / den)
        k.append(torch.norm(v, dim=-1, keepdim=True))                 # k4
        return torch.cat(k, dim=-1)                                   # [B,1,5]


def map_weights_constrained_v51(logits, w_max):
    """
    8 weights:
      w0,w1,w2,w3 >= 0
      w4,w5,w6,w7 signed
    """
    w0_max, w1_max, w2_max, w3_max, w4_max, w5_max, w6_max, w7_max = [float(x) for x in w_max]
    w = torch.zeros_like(logits)

    w[:, :, 0:1] = w0_max * torch.sigmoid(logits[:, :, 0:1])
    w[:, :, 1:2] = w1_max * torch.sigmoid(logits[:, :, 1:2])
    w[:, :, 2:3] = w2_max * torch.sigmoid(logits[:, :, 2:3])
    w[:, :, 3:4] = w3_max * torch.sigmoid(logits[:, :, 3:4])

    w[:, :, 4:5] = w4_max * torch.tanh(logits[:, :, 4:5])
    w[:, :, 5:6] = w5_max * torch.tanh(logits[:, :, 5:6])
    w[:, :, 6:7] = w6_max * torch.tanh(logits[:, :, 6:7])
    w[:, :, 7:8] = w7_max * torch.tanh(logits[:, :, 7:8])
    return w


class PhysicsKANDynamicsV51(nn.Module):
    """
    v5.1 stability patch:
      - reduce control maxes (w5,w6,w7)
      - reduce residual cap (res_max)
      - keep learnable gravity
    """
    def __init__(
        self,
        z_dim=2,
        # ↓↓↓ 关键：把控制项上限压下来，避免饱和爆炸
        w_max=(2., 10., 20., 20., 6., 12., 6., 6.),
        v_eps=0.2,
        gravity_init=9.81,
        gravity_learnable=True,
        # ↓↓↓ 关键：把 residual cap 压到不可能饱和到 3.46 那种程度
        res_max=0.5,
    ):
        super().__init__()
        self.z_dim = int(z_dim)
        self.w_max = w_max
        self.v_eps = float(v_eps)
        self.res_max = float(res_max)

        self.kernels = TrackKernelBank()

        self.gate = nn.Sequential(
            nn.Linear(self.z_dim + 4, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 8),
        )

        # small residual head
        self.residual = nn.Sequential(
            nn.Linear(self.z_dim + 12, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 3),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

        g0 = torch.tensor([0.0, 0.0, -float(gravity_init)], dtype=torch.float32)
        if gravity_learnable:
            self.g_vec = nn.Parameter(g0)
        else:
            self.register_buffer("g_vec", g0)

    def forward(self, x, v, z, x_tgt, b3):
        B = x.shape[0]
        x0 = x.squeeze(1)   # [B,3]
        v0 = v.squeeze(1)   # [B,3]

        r_tgt = (x_tgt - x0)                                        # [B,3]
        d_tgt = torch.norm(r_tgt, dim=-1, keepdim=True).unsqueeze(1)  # [B,1,1]
        r_dir = safe_unit(r_tgt).unsqueeze(1)                       # [B,1,3]

        h = x[:, :, 2:3]
        v_norm = torch.norm(v, dim=-1, keepdim=True).clamp_min(self.v_eps)  # [B,1,1]
        v_dir = v / v_norm

        z_hat = torch.tensor([0., 0., 1.], device=x.device, dtype=x.dtype).view(1, 1, 3)
        n = torch.cross(v_dir, z_hat, dim=-1)
        n_dir = safe_unit(n)

        ker = self.kernels(d_tgt, v, h)  # [B,1,5]

        b3u, e1, e2 = orthonormal_basis_from_b3(b3, eps=1e-6)

        # 5 classic bases (scaled by kernels)
        b0 = ker[:, :, 0:1] * (-r_dir)
        b1 = ker[:, :, 1:2] * (r_dir)
        b2 = ker[:, :, 2:3] * (-v_dir)
        b3g = ker[:, :, 3:4] * z_hat
        b4 = ker[:, :, 4:5] * n_dir

        # control bases (unit)
        b5 = b3u.unsqueeze(1)
        b6 = e1.unsqueeze(1)
        b7 = e2.unsqueeze(1)

        Bmat = torch.stack([b0, b1, b2, b3g, b4, b5, b6, b7], dim=-2)  # [B,1,8,3]

        x_norm = torch.norm(x0, dim=-1, keepdim=True)                # [B,1]
        gate_in = torch.cat(
            [
                z,
                v_norm.squeeze(1),
                h.squeeze(1),
                x_norm,
                d_tgt.squeeze(1),
            ],
            dim=-1,
        )  # [B,z+4]

        logits = self.gate(gate_in).view(B, 1, 8)
        w_pred = map_weights_constrained_v51(logits, self.w_max)      # [B,1,8]
        a_phy = torch.sum(w_pred.unsqueeze(-1) * Bmat, dim=-2)        # [B,1,3]

        # residual is tiny by design
        res_in = torch.cat([z, x0, v0, b3u, safe_unit(r_tgt)], dim=-1)  # [B,z+12]
        a_res = self.res_max * torch.tanh(self.residual(res_in)).view(B, 1, 3)

        a_g = self.g_vec.view(1, 1, 3).to(dtype=x.dtype, device=x.device)
        a_pred = a_g + a_phy + a_res
        return a_pred, w_pred, a_res, a_phy


class DroneWorldModel(nn.Module):
    def __init__(self, z_dim=2):
        super().__init__()
        self.dyn = PhysicsKANDynamicsV51(z_dim=z_dim)

    def forward(self, x, v, z, x_tgt, b3):
        return self.dyn(x, v, z, x_tgt, b3)


# ------------------------------
# Baselines (unchanged)
# ------------------------------

class BlackBoxMLP(nn.Module):
    def __init__(self, z_dim=2, hidden=256, depth=3, a_max=50.0):
        super().__init__()
        self.z_dim = int(z_dim)
        self.a_max = float(a_max)
        in_dim = self.z_dim + 12
        layers = []
        d = in_dim
        for _ in range(int(depth)):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers += [nn.Linear(d, 3)]
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, v, z, x_tgt, b3):
        x0 = x.squeeze(1)
        v0 = v.squeeze(1)
        feat = torch.cat([z, x0, v0, x_tgt, safe_unit(b3)], dim=-1)
        a = self.a_max * torch.tanh(self.net(feat))
        return a.view(a.shape[0], 1, 3)


class BlackBoxKAN(nn.Module):
    def __init__(self, z_dim=2, n_freq=64, hidden=256, depth=2, a_max=50.0):
        super().__init__()
        self.z_dim = int(z_dim)
        self.n_freq = int(n_freq)
        self.a_max = float(a_max)

        self.in_dim = self.z_dim + 12
        self.freq = nn.Parameter(0.1 * torch.randn(self.in_dim, self.n_freq))

        ff_dim = 2 * self.n_freq
        layers = []
        d = ff_dim
        for _ in range(int(depth)):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers += [nn.Linear(d, 3)]
        self.net = nn.Sequential(*layers)

        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, v, z, x_tgt, b3):
        x0 = x.squeeze(1)
        v0 = v.squeeze(1)
        feat = torch.cat([z, x0, v0, x_tgt, safe_unit(b3)], dim=-1)
        proj = feat @ self.freq
        phi = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        a = self.a_max * torch.tanh(self.net(phi))
        return a.view(a.shape[0], 1, 3)


