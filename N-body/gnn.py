import torch
import torch.nn as nn
from typing import Tuple

# 引用你的模块
from physical_kernel import PhysicsKernelBank
from kan import VisualGatingNetwork


# ==========================================
# 1. 黑盒基线层 (Black-Box Baseline)
# ==========================================
class BlackBoxGNNLayer(nn.Module):
    """
    Standard GNN Baseline (Pure MLP).
    它不使用 PhysicsKernelBank，而是直接用 MLP 拟合力。
    这是用来证明“物理先验真的很重要”的靶子。
    """

    def __init__(self, visual_dim=256, hidden_dim=128):
        super().__init__()
        # 输入: z_vis(256) + dist(1) + rel_vel(2) = 259
        self.edge_mlp = nn.Sequential(
            nn.Linear(visual_dim + 1 + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)  # 直接输出力向量 (fx, fy)
        )

    def build_radius_graph(self, x, r_cut):
        # 同样的构图逻辑
        dist_mat = torch.cdist(x, x)
        mask = (dist_mat < r_cut) & (dist_mat > 1e-6)
        src, dst = torch.where(mask)
        return torch.stack([src, dst], dim=0)

    def forward(self, x, v, z):
        edge_index = self.build_radius_graph(x, r_cut=50.0)
        if edge_index.shape[1] == 0:
            return torch.zeros_like(v)

        src, dst = edge_index[0], edge_index[1]
        # 准备输入特征
        rel_pos = x[dst] - x[src]
        rel_vel = v[dst] - v[src]
        dist = torch.norm(rel_pos, dim=-1, keepdim=True)
        # 拼接特征: [Visual_Source, Distance, Relative_Velocity]
        # MLP 需要看到所有信息才能猜出力
        edge_input = torch.cat([z[src], dist, rel_vel], dim=-1)
        # MLP 直接预测力向量
        f_vector = self.edge_mlp(edge_input)
        # 聚合
        total_force = torch.zeros_like(x)
        total_force.index_add_(0, dst, f_vector)
        return total_force


# ==========================================
# 2. 你的物理核方法 (Physics Kernel Method)
# ==========================================
class PhysicsGNNLayer(nn.Module):
    def __init__(self, visual_dim=256, use_kan=False):
        super().__init__()
        self.kernel_bank = PhysicsKernelBank(learnable=True)
        # 注意：这里 num_kernels 设为 8 以匹配你新的 physical_kernel.py
        self.gate = VisualGatingNetwork(input_dim=visual_dim, num_kernels=8, use_kan=use_kan)

    def build_radius_graph(self, x, r_cut):
        dist_mat = torch.cdist(x, x)
        mask = (dist_mat < r_cut) & (dist_mat > 1e-6)
        src, dst = torch.where(mask)
        return torch.stack([src, dst], dim=0)

    def forward(self, x, v, z):
        edge_index = self.build_radius_graph(x, r_cut=50.0)
        if edge_index.shape[1] == 0: return torch.zeros_like(v)
        src, dst = edge_index[0], edge_index[1]
        rel_pos = x[dst] - x[src]
        rel_vel = v[dst] - v[src]
        distance = torch.norm(rel_pos, dim=-1, keepdim=True)
        direction = rel_pos / (distance + 1e-6)
        # --- Physics Logic ---
        # [E, 8]
        kernel_responses = self.kernel_bank(distance, rel_vel)
        # [N, 8] -> [E, 8]
        node_weights = self.gate(z)
        edge_weights = node_weights[src]
        forces = edge_weights * kernel_responses
        # Vector Synthesis (适配 8 个 Kernel)
        f_vector = torch.zeros_like(rel_pos)
        # K0: Gravity (-dir)
        f_vector += -1.0 * forces[:, 0:1] * direction
        # K1: Soft Repulsion (+dir)
        f_vector += 1.0 * forces[:, 1:2] * direction
        # K2: Spring (-dir)
        f_vector += -1.0 * forces[:, 2:3] * direction
        # K3: Stokes Drag (-vel)
        f_vector += -0.5 * forces[:, 3:4] * rel_vel
        # K4: Aero Drag (-vel)
        f_vector += -0.5 * forces[:, 4:5] * rel_vel
        # K5: LJ Repulsion (+dir)
        f_vector += 50.0 * forces[:, 5:6] * direction
        # K6: VdW (-dir)
        f_vector += -1.0 * forces[:, 6:7] * direction
        # K7: Fluid (+dir)
        f_vector += 1.0 * forces[:, 7:8] * direction
        total_force = torch.zeros_like(x)
        total_force.index_add_(0, dst, f_vector)
        return total_force


# ==========================================
# 3. 顶层封装 (Top-Level Wrapper)
# ==========================================
class VisionPhysicsWorldModel(nn.Module):
    def __init__(self, model_type='ours_kan'):
        """
        Args:
            model_type (str):
                - 'baseline_mlp': 纯黑盒 MLP GNN (不含物理公式)
                - 'ours_mlp': 物理核 + MLP Gating
                - 'ours_kan': 物理核 + KAN Gating (SOTA)
        """
        super().__init__()
        self.model_type = model_type
        if model_type == 'baseline_mlp':
            print(f"[Model] Initializing Black-Box Baseline (Pure MLP)...")
            self.gnn = BlackBoxGNNLayer(visual_dim=256)
        elif model_type == 'ours_mlp':
            print(f"[Model] Initializing Physics Kernel with MLP Gating...")
            self.gnn = PhysicsGNNLayer(visual_dim=256, use_kan=False)
        elif model_type == 'ours_kan':
            print(f"[Model] Initializing Physics Kernel with KAN Gating...")
            self.gnn = PhysicsGNNLayer(visual_dim=256, use_kan=True)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        # 残差修正层 (所有模型都有，为了公平)
        self.residual_mlp = nn.Sequential(
            nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2)
        )

    def forward(self, x, v, z, dt=0.1):
        # 1. 计算加速度/力
        acceleration = self.gnn(x, v, z)
        # 2. 半隐式欧拉积分
        v_next = v + acceleration * dt
        # 3. 残差修正
        v_next = v_next + self.residual_mlp(v_next) * 0.01
        # 4. 更新位置
        x_next = x + v_next * dt
        return x_next, v_next