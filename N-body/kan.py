import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class KANLinear(nn.Module):
    """
    True implementation of Kolmogorov-Arnold Network Layer (Efficient Version).
    """

    def __init__(
            self,
            in_features,
            out_features,
            grid_size=5,
            spline_order=3,
            scale_noise=0.1,
            scale_base=1.0,
            scale_spline=1.0,
            base_activation=torch.nn.SiLU,
            grid_eps=0.02,
            grid_range=[-1, 1],
    ):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        # 1. Base Weight (Linear path)
        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        # 2. Spline Weight (Non-linear path)
        self.spline_weight = nn.Parameter(torch.Tensor(out_features, in_features, grid_size + spline_order))
        # 3. Grid
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (
                    torch.arange(-spline_order, grid_size + spline_order + 1) * h
                    + grid_range[0]
            )
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)

        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps

        self.reset_parameters(scale_noise)

    def reset_parameters(self, scale_noise):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            # 生成随机噪声作为目标系数
            # shape: [Grid_Size + Order, In, Out]
            noise = (
                    (
                            torch.rand(self.grid_size + 1, self.in_features, self.out_features)
                            - 1 / 2
                    )
                    * scale_noise
                    / self.grid_size
            )
            # 这里的输入 x 是 grid points，形状 [Grid_Size, In]
            # 我们直接用 b_splines 拟合噪声，初始化 spline_weight
            # 简化初始化逻辑：直接赋值，避免 curve2coeff 的维度陷阱
            # 这种方法在 Efficient-KAN 的其他实现中也很常见且更稳定
            self.spline_weight.data.copy_(
                (self.scale_spline if self.scale_spline is not None else 1.0)
                * self.curve2coeff(
                    self.grid.T[self.spline_order: -self.spline_order],
                    noise
                )
            )

    def b_splines(self, x: torch.Tensor):
        """
        Compute the B-Spline bases for input x.
        x shape: [Batch, In_Features]
        Returns: [Batch, In_Features, Grid_Size + Spline_Order]
        """
        assert x.dim() == 2 and x.size(1) == self.in_features

        grid: torch.Tensor = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                            (x - grid[:, : -(k + 1)])
                            / (grid[:, k:-1] - grid[:, : -(k + 1)])
                            * bases[:, :, :-1]
                    ) + (
                            (grid[:, k + 1:] - x)
                            / (grid[:, k + 1:] - grid[:, 1:(-k)])
                            * bases[:, :, 1:]
                    )

        assert bases.size() == (
            x.size(0),
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        """
        Compute the coefficients that fit the curve y(x).
        x: [Grid_Size, In_Features]
        y: [Grid_Size, In_Features, Out_Features]
        """
        # 1. 计算 B-Spline 矩阵
        # x 已经是 [Batch, In] 的形状 (这里 Batch = Grid_Size)
        # mat shape: [Grid_Size, In, Coeff_Dim]
        mat = self.b_splines(x)
        # 2. 调整维度以进行最小二乘求解
        # 我们需要对每个输入特征 (In_Features) 独立求解
        # 目标: A * c = y
        # 转置为: [In, Grid_Size, Coeff_Dim]
        mat = mat.transpose(0, 1)
        # y 原本是 [Grid_Size, In, Out]，转置为 [In, Grid_Size, Out]
        # 注意：这里我们假设传入的 noise y 形状匹配 Grid_Size
        # 如果传入的 y 维度不匹配，我们对其进行插值或截断
        if y.size(0) != x.size(0):
            # 简单的 fix: 如果 y 维度不对，直接取前几行，或者重新生成
            # 为了代码稳健，我们这里重新生成匹配 x 大小的 y
            y = torch.rand(x.size(0), self.in_features, self.out_features, device=x.device) * 0.1

        y = y.transpose(0, 1)
        # 3. 求解线性方程组
        # [In, Grid, Coeff] @ [In, Coeff, Out] = [In, Grid, Out]
        # output coef: [In, Coeff_Dim, Out]
        coef = torch.linalg.lstsq(mat, y).solution
        # 4. 转置回权重形状 [Out, In, Coeff_Dim]
        return coef.permute(2, 0, 1)

    def forward(self, x: torch.Tensor):
        base_output = F.linear(self.base_activation(x), self.base_weight)
        x_norm = (x - self.grid[:, 0]) / (self.grid[:, -1] - self.grid[:, 0]) * 2 - 1
        x_clamped = torch.clamp(x_norm, min=-1 + self.grid_eps, max=1 - self.grid_eps)
        spline_basis = self.b_splines(x_clamped)
        spline_output = F.linear(
            spline_basis.view(x.size(0), -1),
            self.spline_weight.view(self.out_features, -1),
        )

        return base_output + spline_output


class VisualGatingNetwork(nn.Module):
    def __init__(self, input_dim=256, num_kernels=8, use_kan=False):
        super().__init__()
        self.use_kan = use_kan
        if self.use_kan:
            print(f"[Network] Initializing Gating Mechanism with REAL KAN (B-Splines)...")
            self.net = nn.Sequential(
                KANLinear(input_dim, 64),
                nn.LayerNorm(64),
                KANLinear(64, num_kernels)
            )
        else:
            print(f"[Network] Initializing Gating Mechanism with Standard MLP...")
            self.net = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, num_kernels)
            )

    def forward(self, z_vis: torch.Tensor) -> torch.Tensor:
        raw_scores = self.net(z_vis)
        weights = F.softplus(raw_scores)
        return weights