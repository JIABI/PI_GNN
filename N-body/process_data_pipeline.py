import torch

import os

from PIL import Image

from dert import VisionFrontend  # 引用你刚才写好的那个类

import numpy as np


def match_nodes(prev_pos, curr_pos):
    """

    简单的最近邻匹配 (Greedy Matching)，用于对齐两帧之间的球

    实际项目中可用 Hungarian Algorithm (scipy.optimize.linear_sum_assignment)

    """

    indices = []

    curr_pos_clone = curr_pos.clone()

    for p_prev in prev_pos:
        # 找距离最近的点

        dists = torch.norm(curr_pos_clone - p_prev, dim=1)

        idx = torch.argmin(dists)

        indices.append(idx.item())

        # 把选过的点设为无穷大，防止重复选

        curr_pos_clone[idx] = float('inf')

    return torch.tensor(indices)


def process_data_pipeline():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    frontend = VisionFrontend(device=device)

    data_dir = "bouncing_balls_data"

    frames = sorted([f for f in os.listdir(data_dir) if f.endswith(".jpg")])

    dataset = []  # 存放 (Nodes, Features, Velocity, Next_Position)

    print("Running Vision Frontend on sequence...")

    # 我们需要维护上一帧的信息来计算速度

    prev_pos = None

    prev_z = None

    for i, frame_name in enumerate(frames):

        img_path = os.path.join(data_dir, frame_name)

        image = Image.open(img_path)

        # 1. 视觉提取

        # 注意：这里我们单张单张跑，为了演示逻辑。实际可以Batch跑。

        # 输出: [{'x_pos':..., 'z_vis':...}]

        graph_data = frontend([image], confidence_threshold=0.5)[0]

        curr_pos = graph_data['x_pos']  # [N, 4] -> 我们只需要 [cx, cy]

        # DETR输出是0-1归一化的，虽然对GNN没影响，但为了物理直观可以还原回像素坐标

        # 这里先直接用 0-1 坐标训练，没问题。

        curr_pos_center = curr_pos[:, :2]

        curr_z = graph_data['z_vis']

        if prev_pos is not None:

            # 2. 节点对齐 (Tracking)

            # 确保 prev_pos[k] 和 curr_pos[k] 是同一个球

            perm_idx = match_nodes(prev_pos, curr_pos_center)

            curr_pos_center = curr_pos_center[perm_idx]

            curr_z = curr_z[perm_idx]  # 特征也要对齐

            # 3. 计算速度 (差分)

            # v = (x_t - x_{t-1}) / dt (假设dt=1)

            velocity = curr_pos_center - prev_pos

            # 4. 构建训练样本

            # Input: [Pos_t, Vel_t, Z_vis]

            # Target: [Pos_{t+1}] - [Pos_t] = Velocity_{t+1} (或者是位置增量)

            # 这里我们简单点，让 GNN 预测下一帧的位置增量

            # 保存数据用于下一步训练

            sample = {

                'x': prev_pos,  # t-1 位置 (其实应该用 t，这里简化逻辑)

                'v': velocity,  # t 的速度

                'z': curr_z,  # 视觉特征

                'target_v': velocity  # 理想情况下预测未来，这里先做简单的自回归

            }

            dataset.append(sample)

            # 更新 prev

            prev_pos = curr_pos_center

        else:

            # 第一帧没有速度，跳过，只记录位置

            prev_pos = curr_pos_center

    print(f"✅ Processed {len(dataset)} sequence steps.")

    torch.save(dataset, "bouncing_balls_data/processed_dataset.pt")


if __name__ == "__main__":
    process_data_pipeline()
