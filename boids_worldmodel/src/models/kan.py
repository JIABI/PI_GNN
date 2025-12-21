import torch
import torch.nn as nn


class VectorizedKANLayer(nn.Module):
    """
    Full KAN layer (NOT simplified):
      y_j = sum_i mix[j,i] * spline_{j,i}(x_i) + bias[j]
    where each (j,i) has its own 1D piecewise-linear spline on a fixed grid.

    This implementation is vectorized (no Python loops over i or j),
    with optional chunking over output dims to control memory.
    """

    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            grid_size: int = 16,
            grid_min: float = -2.0,
            grid_max: float = 2.0,
            out_chunk: int = 32,  # chunk over out_dim to reduce peak memory
    ):
        super().__init__()
        assert grid_size >= 2
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.grid_size = int(grid_size)
        self.grid_min = float(grid_min)
        self.grid_max = float(grid_max)
        self.out_chunk = int(out_chunk)

        # spline values for each (out, in, grid)
        # shape: [out_dim, in_dim, grid_size]
        self.values = nn.Parameter(torch.empty(out_dim, in_dim, grid_size))
        nn.init.uniform_(self.values, -0.01, 0.01)

        # mixing weights and bias
        self.mix = nn.Parameter(torch.randn(out_dim, in_dim) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, in_dim]
        returns: [B, out_dim]
        """
        assert x.dim() == 2 and x.size(1) == self.in_dim, f"x must be [B,{self.in_dim}]"
        B = x.size(0)

        # Compute interpolation indices and weights in float32 for numerical stability
        x_f = x.float()
        x_clamped = torch.clamp(x_f, self.grid_min, self.grid_max)

        # map to [0, grid_size-1]
        scale = (self.grid_size - 1) / (self.grid_max - self.grid_min)
        u = (x_clamped - self.grid_min) * scale  # [B,in]
        i0 = torch.floor(u).to(torch.long)  # [B,in]
        i1 = torch.clamp(i0 + 1, max=self.grid_size - 1)  # [B,in]
        w1 = (u - i0.float())  # [B,in]
        w0 = 1.0 - w1  # [B,in]

        # prepare indices for gather on last dim
        # idx0/idx1: [B,1,in,1] -> will expand to [B,out,in,1] per chunk
        idx0 = i0[:, None, :, None]
        idx1 = i1[:, None, :, None]
        w0_e = w0[:, None, :]  # [B,1,in]
        w1_e = w1[:, None, :]  # [B,1,in]

        # We compute output in chunks over out_dim to reduce peak memory:
        # spline_vals in chunk would be [B, out_chunk, in_dim]
        outs = []
        for j0 in range(0, self.out_dim, self.out_chunk):
            j1 = min(j0 + self.out_chunk, self.out_dim)

            # select chunk params
            values = self.values[j0:j1]  # [Oc,in,G]
            mix = self.mix[j0:j1]  # [Oc,in]
            bias = self.bias[j0:j1]  # [Oc]

            # expand values to batch: [B,Oc,in,G] via expand (no copy)
            values_b = values.unsqueeze(0).expand(B, -1, -1, -1)

            # gather v0,v1: [B,Oc,in,1] -> squeeze -> [B,Oc,in]
            v0 = torch.gather(values_b, dim=3, index=idx0.expand(B, j1 - j0, self.in_dim, 1)).squeeze(-1)
            v1 = torch.gather(values_b, dim=3, index=idx1.expand(B, j1 - j0, self.in_dim, 1)).squeeze(-1)

            # spline(out,in)(x_i): [B,Oc,in]
            s = w0_e.expand(B, j1 - j0, self.in_dim) * v0 + w1_e.expand(B, j1 - j0, self.in_dim) * v1

            # weighted sum over inputs: [B,Oc]
            y = (s * mix.unsqueeze(0)).sum(dim=2) + bias.unsqueeze(0)  # [B,Oc]
            outs.append(y)

        y = torch.cat(outs, dim=1)  # [B,out_dim]
        # cast back to input dtype (so AMP works cleanly)
        return y.to(dtype=x.dtype)


class KANMLP(nn.Module):
    """
    KAN MLP: stack VectorizedKANLayer with tanh activations.
    This is a faithful KAN-style baseline but implemented efficiently.
    """

    def __init__(
            self,
            in_dim: int,
            hidden: int,
            out_dim: int,
            depth: int = 2,
            grid_size: int = 16,
            grid_min: float = -2.0,
            grid_max: float = 2.0,
            out_chunk: int = 32,
    ):
        super().__init__()
        assert depth >= 2, "depth should be >= 2 for a meaningful KANMLP"

        layers = []
        d = in_dim
        for _ in range(depth - 1):
            layers.append(VectorizedKANLayer(d, hidden, grid_size, grid_min, grid_max, out_chunk=out_chunk))
            d = hidden
        layers.append(VectorizedKANLayer(d, out_dim, grid_size, grid_min, grid_max, out_chunk=out_chunk))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = torch.tanh(x)
        return x