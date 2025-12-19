import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Utils
# -----------------------------
def safe_unit(x, eps=1e-6):
    return x / (torch.norm(x, dim=-1, keepdim=True) + eps)


def orthonormal_basis_from_b3(b3, eps=1e-6):
    """
    b3: [B,3]  (body z-axis / thrust axis in world)
    returns:
      b3u,e1,e2: [B,3] orthonormal basis
    """
    b3u = safe_unit(b3, eps=eps)
    a = torch.tensor([1.0, 0.0, 0.0], device=b3.device, dtype=b3.dtype).view(1, 3).expand_as(b3u)
    parallel = (torch.abs((a * b3u).sum(dim=-1, keepdim=True)) > 0.95).float()
    a2 = torch.tensor([0.0, 1.0, 0.0], device=b3.device, dtype=b3.dtype).view(1, 3).expand_as(b3u)
    a = (1.0 - parallel) * a + parallel * a2

    e1 = safe_unit(torch.cross(b3u, a, dim=-1), eps=eps)
    e2 = safe_unit(torch.cross(b3u, e1, dim=-1), eps=eps)
    return b3u, e1, e2


# -----------------------------
# Kernel bank (bounded + normalized)
# -----------------------------
class TrackKernelBank(nn.Module):
    """
    Bounded/normalized kernel bank to avoid unbounded scale injection.
    returns ker: [B,1,5]
    """
    def __init__(self, ground_eps=0.05, d0=5.0, v0=5.0, d_clip=3.0, v_clip=3.0, gk_clip=10.0):
        super().__init__()
        self.ground_eps = float(ground_eps)
        self.d0 = float(d0)
        self.v0 = float(v0)
        self.d_clip = float(d_clip)
        self.v_clip = float(v_clip)
        self.gk_clip = float(gk_clip)

    def forward(self, d_tgt, v, h):
        """
        d_tgt: [B,1,1]
        v:     [B,1,3]
        h:     [B,1,1]
        """
        # normalized+clipped distance
        d = torch.clamp(d_tgt / self.d0, 0.0, self.d_clip)  # [B,1,1]

        # normalized+clipped speed
        v_norm = torch.norm(v, dim=-1, keepdim=True)  # [B,1,1]
        vn = torch.clamp(v_norm / self.v0, 0.0, self.v_clip)
        v2n = torch.tanh(vn * vn)  # bounded

        # bounded ground kernel
        den = F.softplus(h + 0.5) + self.ground_eps
        gk = torch.clamp(1.0 / den, 0.0, self.gk_clip)

        k0 = torch.exp(-1.5 * (d ** 2))   # (0,1]
        k1 = d                            # [0,d_clip]
        k2 = v2n                          # (0,1)
        k3 = gk                           # [0,gk_clip]
        k4 = vn                           # [0,v_clip]
        return torch.cat([k0, k1, k2, k3, k4], dim=-1)


def map_weights_constrained(logits, w_max):
    """
    8 weights:
      w0,w2,w3 >= 0
      w1 signed
      w4,w5,w6,w7 signed

    NOTE: We keep this 8-d layout to stay compatible with:
      - teacher: w_pred[:,:,2:4]
      - ctrl reg: w_pred[:,:,5:8]
    """
    w0_max, w1_max, w2_max, w3_max, w4_max, w5_max, w6_max, w7_max = [float(x) for x in w_max]
    w = torch.zeros_like(logits)

    w[:, :, 0:1] = w0_max * torch.sigmoid(logits[:, :, 0:1])   # >=0
    w[:, :, 1:2] = w1_max * torch.tanh(logits[:, :, 1:2])      # signed
    w[:, :, 2:3] = w2_max * torch.sigmoid(logits[:, :, 2:3])   # >=0  (drag slot)
    w[:, :, 3:4] = w3_max * torch.sigmoid(logits[:, :, 3:4])   # >=0  (ground slot)

    w[:, :, 4:5] = w4_max * torch.tanh(logits[:, :, 4:5])
    w[:, :, 5:6] = w5_max * torch.tanh(logits[:, :, 5:6])
    w[:, :, 6:7] = w6_max * torch.tanh(logits[:, :, 6:7])
    w[:, :, 7:8] = w7_max * torch.tanh(logits[:, :, 7:8])
    return w


# -----------------------------
# PhysicsKAN (DataDyn)
# -----------------------------
class PhysicsKANDynamicsV53_DataDyn(nn.Module):
    """
    PhysicsKAN + Data-driven actuation term (linear acceleration semantics):

      a_pred = a_phy + a_data + a_res - g

    Key points:
      - a_imu_w should be linear acceleration in world (R*a_body - g).
      - If you follow that dataset convention, IMU loss should be:
            mse(a_pred, a_imu_w)
      - Gate features include cheap invariants that materially improve rollout.
    """

    def __init__(
        self,
        z_dim=2,
        w_max=(2., 10., 20., 20., 6., 12., 6., 6.),
        v_eps=0.2,
        gravity_init=9.81,
        gravity_learnable=True,
        res_max=0.5,
        # actuation caps
        thrust_max=25.0,
        lat_max=15.0,
        enable_lateral=True,
        # kernel normalization
        d0=5.0,
        v0=5.0,
        d_clip=3.0,
        v_clip=3.0,
        gk_clip=10.0,
    ):
        super().__init__()
        self.z_dim = int(z_dim)
        self.w_max = w_max
        self.v_eps = float(v_eps)
        self.res_max = float(res_max)

        self.thrust_max = float(thrust_max)
        self.lat_max = float(lat_max)
        self.enable_lateral = bool(enable_lateral)

        self.d0 = float(d0)
        self.v0 = float(v0)
        self.d_clip = float(d_clip)
        self.v_clip = float(v_clip)
        self.gk_clip = float(gk_clip)

        self.kernels = TrackKernelBank(
            ground_eps=0.05,
            d0=self.d0,
            v0=self.v0,
            d_clip=self.d_clip,
            v_clip=self.v_clip,
            gk_clip=self.gk_clip,
        )

        # ------------------------------------------------------------------
        # Gate features
        # ------------------------------------------------------------------
        # Base (v53):
        #   [ z,
        #     vn, hn, dn,
        #     r_proj(b3,e1,e2), v_proj(b3,e1,e2) ]
        # Extra (v53+K3): low-dim *invariants* that retain critical geometry
        # for UAV control while keeping the model lightweight:
        #   cos(br)=<b3, r_dir>, cos(bv)=<b3, v_dir>, cos(rv)=<r_dir, v_dir>,
        #   r_xy_norm, r_z_norm
        self._n_gate_extra = 5
        gate_in_dim = self.z_dim + 10 + self._n_gate_extra

        self.gate = nn.Sequential(
            nn.Linear(gate_in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 8),
        )

        # residual: [z, x0, v0, b3u, r_dir] => z + 12
        self.residual = nn.Sequential(
            nn.Linear(self.z_dim + 12, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 3),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

        # structured actuation head from same gate_in
        out_dim = 3 if self.enable_lateral else 1
        self.act_head = nn.Sequential(
            nn.Linear(gate_in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, out_dim),
        )
        nn.init.zeros_(self.act_head[-1].weight)
        nn.init.zeros_(self.act_head[-1].bias)

        g0 = torch.tensor([0.0, 0.0, float(gravity_init)], dtype=torch.float32)
        if gravity_learnable:
            self.g_vec = nn.Parameter(g0)
        else:
            self.register_buffer("g_vec", g0)

    def get_gravity_world(self, device=None, dtype=None):
        """
        Returns gravity vector in world frame: [1,1,3]
        """
        g = self.g_vec.view(1, 1, 3)
        if device is not None:
            g = g.to(device=device)
        if dtype is not None:
            g = g.to(dtype=dtype)
        return g

    def set_kernel_scales(
        self,
        *,
        d0=None,
        v0=None,
        d_clip=None,
        v_clip=None,
        gk_clip=None,
    ):
        """Update kernel normalization parameters in-place.

        Intended for *data-driven calibration* of kernel scales (e.g., set d0/v0
        to training-set quantiles and relax clips) without changing the rest of
        the codebase.
        """
        if d0 is not None:
            self.d0 = float(d0)
        if v0 is not None:
            self.v0 = float(v0)
        if d_clip is not None:
            self.d_clip = float(d_clip)
        if v_clip is not None:
            self.v_clip = float(v_clip)
        if gk_clip is not None:
            self.gk_clip = float(gk_clip)

        # Propagate to kernel bank
        self.kernels.d0 = float(self.d0)
        self.kernels.v0 = float(self.v0)
        self.kernels.d_clip = float(self.d_clip)
        self.kernels.v_clip = float(self.v_clip)
        self.kernels.gk_clip = float(self.gk_clip)

    def forward(self, x, v, z, x_tgt, b3):
        """
        x:     [B,1,3]
        v:     [B,1,3]
        z:     [B,z_dim]
        x_tgt: [B,3]   (you may pass x_next here; name kept for compatibility)
        b3:    [B,3]

        returns:
          a_pred [B,1,3], w_pred [B,1,8], a_res [B,1,3], a_phy [B,1,3],
          a_data [B,1,3], act_raw [B, 3 or 1]
        """
        B = x.shape[0]
        x0 = x.squeeze(1)  # [B,3]
        v0 = v.squeeze(1)  # [B,3]

        r_tgt = (x_tgt - x0)  # [B,3]
        d_tgt = torch.norm(r_tgt, dim=-1, keepdim=True).unsqueeze(1)  # [B,1,1]
        r_dir = safe_unit(r_tgt).unsqueeze(1)  # [B,1,3]

        h = x[:, :, 2:3]  # [B,1,1]
        v_norm = torch.norm(v, dim=-1, keepdim=True).clamp_min(self.v_eps)  # [B,1,1]
        v_dir = v / v_norm

        z_hat = torch.tensor([0., 0., 1.], device=x.device, dtype=x.dtype).view(1, 1, 3)

        # basis from b3
        b3u, e1, e2 = orthonormal_basis_from_b3(b3, eps=1e-6)  # [B,3]
        b3u1 = b3u.unsqueeze(1)  # [B,1,3]
        e11 = e1.unsqueeze(1)
        e21 = e2.unsqueeze(1)

        # turn direction: cross(b3, r_dir) (in-plane yaw-like direction)
        turn = torch.cross(b3u, r_dir.squeeze(1), dim=-1)  # [B,3]
        turn_dir = safe_unit(turn).unsqueeze(1)            # [B,1,3]

        # kernels (bounded)
        ker = self.kernels(d_tgt, v, h)  # [B,1,5]

        # -------------------------
        # Physics bases (8, compatible indices)
        #   0: attraction along -r_dir (>=0)
        #   1: signed along r_dir (signed)
        #   2: drag along -v_dir (>=0)   <-- teacher slot
        #   3: ground along +z_hat (>=0) <-- teacher slot
        #   4: thrust-axis bias along b3u (signed)
        #   5: lateral e1 (signed)       <-- ctrl reg slot
        #   6: lateral e2 (signed)       <-- ctrl reg slot
        #   7: turn_dir (signed)         <-- ctrl reg slot
        # -------------------------
        b0 = ker[:, :, 0:1] * (-r_dir)
        b1 = ker[:, :, 1:2] * (r_dir)
        b2 = ker[:, :, 2:3] * (-v_dir)            # drag-like
        b3g = ker[:, :, 3:4] * z_hat              # ground-like
        b4 = ker[:, :, 4:5] * b3u1                # thrust-axis bias
        b5 = e11                                  # lateral axis 1
        b6 = e21                                  # lateral axis 2
        b7 = turn_dir

        Bmat = torch.stack([b0, b1, b2, b3g, b4, b5, b6, b7], dim=-2)  # [B,1,8,3]

        # -------------------------
        # Gate features
        # -------------------------
        # normalized scalars
        vn = torch.clamp((v_norm / self.v0), 0.0, self.v_clip).squeeze(1)  # [B,1]
        dn = torch.clamp((d_tgt / self.d0), 0.0, self.d_clip).squeeze(1)   # [B,1]
        hn = torch.tanh(h.squeeze(1) / 5.0)                                # [B,1] stable

        # projections of r and v on {b3,e1,e2}
        rb3 = ((r_tgt * b3u).sum(dim=-1, keepdim=True) / self.d0)
        re1 = ((r_tgt * e1).sum(dim=-1, keepdim=True) / self.d0)
        re2 = ((r_tgt * e2).sum(dim=-1, keepdim=True) / self.d0)
        vb3 = ((v0 * b3u).sum(dim=-1, keepdim=True) / self.v0)
        ve1 = ((v0 * e1).sum(dim=-1, keepdim=True) / self.v0)
        ve2 = ((v0 * e2).sum(dim=-1, keepdim=True) / self.v0)

        r_proj = torch.clamp(torch.cat([rb3, re1, re2], dim=-1), -self.d_clip, self.d_clip)  # [B,3]
        v_proj = torch.clamp(torch.cat([vb3, ve1, ve2], dim=-1), -self.v_clip, self.v_clip)  # [B,3]

        # --- Extra low-dim invariants (K3) ---
        # Cosines (direction-only): robust to scale and reduce long-horizon drift.
        r_dir0 = r_dir.squeeze(1)  # [B,3]
        v_dir0 = v_dir.squeeze(1)  # [B,3]
        cos_br = (b3u * r_dir0).sum(dim=-1, keepdim=True)      # [B,1]
        cos_bv = (b3u * v_dir0).sum(dim=-1, keepdim=True)      # [B,1]
        cos_rv = (r_dir0 * v_dir0).sum(dim=-1, keepdim=True)   # [B,1]

        # Normalized target displacement components
        r_xy = (torch.norm(r_tgt[:, 0:2], dim=-1, keepdim=True) / (self.d0 + 1e-6))
        r_xy = torch.clamp(r_xy, 0.0, self.d_clip)
        r_z = (r_tgt[:, 2:3] / (self.d0 + 1e-6))
        r_z = torch.clamp(r_z, -self.d_clip, self.d_clip)

        extra = torch.cat([cos_br, cos_bv, cos_rv, r_xy, r_z], dim=-1)  # [B,5]

        gate_in = torch.cat([z, vn, hn, dn, r_proj, v_proj, extra], dim=-1)  # [B, z+10+5]

        # --- make gate_in match expected dim (robust to z_dim mismatch) ---
        expected = self.gate[0].in_features  # gate's Linear input dim
        cur = gate_in.shape[-1]
        if cur < expected:
            pad = torch.zeros((B, expected - cur), device=gate_in.device, dtype=gate_in.dtype)
            gate_in = torch.cat([gate_in, pad], dim=-1)
        elif cur > expected:
            gate_in = gate_in[:, :expected]

        # physics mixture
        logits = self.gate(gate_in).view(B, 1, 8)
        w_pred = map_weights_constrained(logits, self.w_max)           # [B,1,8]
        a_phy = torch.sum(w_pred.unsqueeze(-1) * Bmat, dim=-2)         # [B,1,3]

        # structured actuation
        act_raw = self.act_head(gate_in)  # [B,1] or [B,3]
        if self.enable_lateral:
            T_logits = act_raw[:, 0:1]
            u12 = act_raw[:, 1:3]
        else:
            T_logits = act_raw
            u12 = None

        T = self.thrust_max * torch.sigmoid(T_logits)  # [B,1], >=0
        a_thrust = T.view(B, 1, 1) * b3u.view(B, 1, 3)  # [B,1,3]

        if self.enable_lateral:
            u = self.lat_max * torch.tanh(u12)  # [B,2]
            a_lat = (
                u[:, 0:1].view(B, 1, 1) * e1.view(B, 1, 3)
                + u[:, 1:2].view(B, 1, 1) * e2.view(B, 1, 3)
            )
        else:
            a_lat = torch.zeros_like(a_thrust)

        a_data = a_thrust + a_lat

        # residual
        res_in = torch.cat([z, x0, v0, b3u, safe_unit(r_tgt)], dim=-1)  # [B,z+12]
        a_res = self.res_max * torch.tanh(self.residual(res_in)).view(B, 1, 3)

        # gravity (world)
        a_g = self.get_gravity_world(device=x.device, dtype=x.dtype)  # [1,1,3]

        # NOTE: output is linear acceleration in world
        a_pred = a_phy + a_data + a_res - a_g
        return a_pred, w_pred, a_res, a_phy, a_data, act_raw


class DroneWorldModel(nn.Module):
    def __init__(self, z_dim=2, res_max=0.5, thrust_max=25.0, lat_max=15.0, enable_lateral=True):
        super().__init__()
        self.dyn = PhysicsKANDynamicsV53_DataDyn(
            z_dim=z_dim,
            res_max=res_max,
            thrust_max=thrust_max,
            lat_max=lat_max,
            enable_lateral=enable_lateral,
        )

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
