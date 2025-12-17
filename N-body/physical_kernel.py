import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsKernelBank(nn.Module):
    """
    The Ultimate Arsenal of Physics Laws (Stable Edition).
    Major Improvements:
    1. Numerical Stability: Added softening to gravity and hard clamping to LJ potential.
    2. Scale Matching: Initialized parameters to fit pixel-space coordinates (0-200).
    """

    def __init__(self, learnable: bool = True):
        super().__init__()
        # --- Learnable Physical Parameters ---
        # 1. Repulsion Scale (gamma):
        # Gaussian = exp(-gamma * r^2).
        # If r=10 pixels, r^2=100. We want exp(-gamma*100) to be significant.
        # So gamma should be around 0.01 ~ 0.1.
        # log(0.05) approx -3.0.
        # Initializing at -3.0 makes the soft repulsion effective at pixel scale.
        self.log_gamma = nn.Parameter(torch.tensor(-3.0)) if learnable else torch.tensor(-3.0)
        # 2. Hard Core Radius (sigma):
        # This represents the physical size of the ball.
        # If ball radius is approx 5-10 pixels.
        # log(5) approx 1.6.
        # Initializing at 2.0 (sigma ~ 7.3) is much safer than -1.0.
        self.log_sigma = nn.Parameter(torch.tensor(2.0)) if learnable else torch.tensor(2.0)
        # 3. Smoothing Length (h): For Fluid SPH kernels.
        self.log_h = nn.Parameter(torch.tensor(3.0)) if learnable else torch.tensor(3.0)

    def forward(self, distance: torch.Tensor, rel_velocity: torch.Tensor) -> torch.Tensor:
        """
        Args:
            distance: [E, 1] Scalar distance between nodes.
            rel_velocity: [E, 2] Relative velocity vector.
        Returns:
            kernels: [E, 8] Response values.
        """
        # 数值稳定常数
        epsilon = 1e-4
        # 恢复参数 (Ensure positivity)
        gamma = torch.exp(self.log_gamma)
        sigma = torch.exp(self.log_sigma)
        h = torch.exp(self.log_h)
        # ==================================================================
        # Group A: Radial Forces
        # ==================================================================
        # 0. Inverse Square Law (Gravity/Electrostatics)
        # Improvement: Added 'Softening Length' (+ 10.0)
        # Prevents explosion when particles overlap (r -> 0)
        k_gravity = 1.0 / (distance ** 2 + 10.0)
        # 1. Gaussian Repulsion (Soft Collision)
        k_soft_repulsion = torch.exp(-gamma * (distance ** 2))
        # 2. Linear Harmonic (Springs)
        k_spring = distance
        # 5. Lennard-Jones Repulsion (The "Hard" Pauli Wall)
        # Formula: (sigma/r)^12
        # CRITICAL FIX: Clamp r to avoid division by zero
        r_safe = torch.clamp(distance, min=1.0)
        ratio = sigma / r_safe
        # Calculate Potential
        raw_lj = torch.pow(ratio, 12)
        # CRITICAL FIX: Clamp the output force magnitude!
        # Prevents gradients from hitting NaN or Infinity.
        k_lj_repulsion = torch.clamp(raw_lj, max=100.0)
        # 6. Van der Waals Attraction
        # Formula: (sigma/r)^6
        raw_vdw = torch.pow(ratio, 6)
        k_vdw = torch.clamp(raw_vdw, max=100.0)
        # 7. SPH Poly6 Kernel (Fluid Density)
        q = distance / (h + epsilon)
        k_fluid = torch.relu((1 - q ** 2) ** 3)

        # ==================================================================
        # Group B: Velocity Dependent Forces
        # ==================================================================

        # 3. Stokes Drag (Linear Viscosity)
        k_stokes_drag = torch.ones_like(distance)

        # 4. Aerodynamic Drag (Quadratic)
        # F ~ |v|v
        rel_speed = torch.norm(rel_velocity, dim=-1, keepdim=True)
        # Clamp speed to prevent instability at extremely high speeds
        k_aero_drag = torch.clamp(rel_speed, max=50.0)

        # ==================================================================
        # Stack & Return
        # ==================================================================
        kernels = torch.cat([
            k_gravity,  # 0
            k_soft_repulsion,  # 1
            k_spring,  # 2
            k_stokes_drag,  # 3
            k_aero_drag,  # 4
            k_lj_repulsion,  # 5
            k_vdw,  # 6
            k_fluid  # 7
        ], dim=-1)
        return kernels