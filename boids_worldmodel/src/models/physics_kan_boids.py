import torch

import torch.nn as nn

import torch.nn.functional as F


def minimum_image_dp(dp: torch.Tensor) -> torch.Tensor:
    """

    Periodic minimum-image convention for positions in [0,1).

    dp: [...,2] raw difference p_j - p_i

    return: wrapped dp in [-0.5, 0.5)

    """

    return (dp + 0.5) % 1.0 - 0.5


class BoidsKernelBank(nn.Module):
    """

    Continuous kernel bank over distance r using learnable RBFs:

      phi_k(r) = exp(-0.5 * ((r - c_k)/sigma_k)^2)

    """

    def __init__(self, K: int = 16, r_max: float = 0.6):
        super().__init__()

        self.K = int(K)

        self.rbf_centers = nn.Parameter(torch.linspace(0.0, float(r_max), self.K))

        self.rbf_logsig = nn.Parameter(torch.zeros(self.K))  # log widths

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        """

        r: [E,1]

        return phi: [E,K]

        """

        # r is assumed finite and >= 0

        sig = torch.exp(self.rbf_logsig)[None, :] + 1e-6

        c = self.rbf_centers[None, :]

        return torch.exp(-0.5 * ((r - c) / sig) ** 2)


class PhysicsKANBoidsEdge(nn.Module):
    """

    Physics-conditioned kernelized edge message for Boids.

    Basis vectors (2D):

      b_align = dv

      b_cohes = dp

      b_sep   = -dp/(r^2+eps) gated by g_sep(r)=sigmoid(alpha*(r0-r))

    Key features:

      - distance kernel bank (continuous)

      - action-conditioned gating over kernels

      - independent distance strengths for {align,cohes,sep}

      - conservative residual branch

    v3 stability:

      - r_eff clamp to avoid invr2 blow-up under AMP

      - strengths bounded by tanh

      - w_sep bounded

    """

    def __init__(

            self,

            action_emb_dim: int = 16,

            K: int = 16,

            msg_dim: int = 128,

            hidden: int = 128,

            r_max: float = 0.6,

            use_residual: bool = True,

            residual_scale: float = 0.03,

            # separation gate defaults (unit box typical):

            sep_r0_init: float = 0.05,

            sep_alpha: float = 50.0,

            # numerical stability:

            r_min: float = 0.01,  # lower bound for r to prevent 1/r^2 explosion

            max_w_sep: float = 10.0,  # cap separation mixing weight

    ):

        super().__init__()

        self.msg_dim = int(msg_dim)

        self.use_residual = bool(use_residual)

        self.residual_scale = float(residual_scale)

        self.r_min = float(r_min)

        self.max_w_sep = float(max_w_sep)

        self.kbank = BoidsKernelBank(K=int(K), r_max=float(r_max))

        K = int(K)

        # action -> gate over kernel features

        self.gate_k = nn.Sequential(

            nn.Linear(action_emb_dim, hidden),

            nn.ReLU(inplace=True),

            nn.Linear(hidden, K),

        )

        # map kernel features to 3 interaction strengths (align/cohes/sep)

        self.str_proj = nn.Linear(K, 3, bias=False)

        nn.init.normal_(self.str_proj.weight, mean=0.0, std=0.05)

        # geometry -> base mixing logits (small)

        # inputs: dp(2), dv(2), r(1), invr(1), invr2(1)  -> 7 dims

        self.base_logits = nn.Sequential(

            nn.Linear(2 + 2 + 1 + 1 + 1, hidden),

            nn.ReLU(inplace=True),

            nn.Linear(hidden, 3),

        )

        # separation gate (learnable r0, fixed alpha)

        self.sep_r0 = nn.Parameter(torch.tensor(float(sep_r0_init)))

        self.sep_alpha = float(sep_alpha)

        # project 2D physical vector to msg space if needed

        if self.msg_dim != 2:

            self.phys_proj = nn.Sequential(

                nn.Linear(2, hidden),

                nn.ReLU(inplace=True),

                nn.Linear(hidden, self.msg_dim),

            )

        else:

            self.phys_proj = None

        if self.use_residual:
            # residual: geometry + action

            self.res_mlp = nn.Sequential(

                nn.Linear(2 + 2 + 1 + action_emb_dim, hidden),

                nn.ReLU(inplace=True),

                nn.Linear(hidden, self.msg_dim),

            )

    def forward(

            self,

            p_i: torch.Tensor, v_i: torch.Tensor,

            p_j: torch.Tensor, v_j: torch.Tensor,

            action_emb_i: torch.Tensor,

    ) -> torch.Tensor:

        """

        p_i,p_j: [E,2] in [0,1)

        v_i,v_j: [E,2]

        action_emb_i: [E,action_emb_dim]

        return: m_ij [E,msg_dim]

        """

        # periodic dp

        dp = minimum_image_dp(p_j - p_i)  # [E,2]

        dv = v_j - v_i  # [E,2]

        # raw distance

        r_raw = torch.norm(dp, dim=-1, keepdim=True)  # [E,1]

        # stability: clamp r to avoid 1/r^2 explosion

        r0 = torch.clamp(self.sep_r0, 0.0, 0.5)  # safe in unit box

        r = torch.clamp(r_raw, min=self.r_min)  # r_eff

        invr = 1.0 / r

        invr2 = invr * invr

        # kernel features over r (use stable r)

        phi = self.kbank(r)  # [E,K]

        gk = torch.sigmoid(self.gate_k(action_emb_i))  # [E,K]

        kfeat = phi * gk  # [E,K]

        # strengths per interaction type

        strengths = self.str_proj(kfeat) / (kfeat.size(-1) ** 0.5)  # [E,3]

        strengths = torch.tanh(strengths)  # bound to [-1,1] for stability

        s_align = strengths[:, 0:1]

        s_cohes = strengths[:, 1:2]

        s_sep = strengths[:, 2:3]

        # base mixing (sign constraints)

        geom_feat = torch.cat([dp, dv, r, invr, invr2], dim=-1)  # [E,7]

        logits = self.base_logits(geom_feat)  # [E,3]

        w_align = torch.tanh(logits[:, 0:1])  # [-1,1]

        w_cohes = torch.tanh(logits[:, 1:2])  # [-1,1]

        w_sep = torch.clamp(F.softplus(logits[:, 2:3]), max=self.max_w_sep)  # [0, max]

        # separation gate uses raw distance (but remains finite)

        g_sep = torch.sigmoid(self.sep_alpha * (r0 - r_raw))  # [E,1]

        # bases

        b_align = dv

        b_cohes = dp

        b_sep = (-dp) * invr2 * g_sep  # stable invr2 due to clamp

        # combine

        phys2 = (s_align * w_align) * b_align + (s_cohes * w_cohes) * b_cohes + (s_sep * w_sep) * b_sep  # [E,2]

        if self.phys_proj is not None:

            m_phys = self.phys_proj(phys2)  # [E,msg_dim]

        else:

            m_phys = phys2  # [E,2]

        if not self.use_residual:
            return m_phys

        res_feat = torch.cat([dp, dv, r, action_emb_i], dim=-1)

        m_res = self.res_mlp(res_feat)

        return m_phys + self.residual_scale * m_res

