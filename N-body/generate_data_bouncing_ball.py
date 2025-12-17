import numpy as np
from PIL import Image, ImageDraw
import os
import shutil


def generate_nbody_data(num_frames=500, width=200, height=200, num_balls=5):
    """
    生成 N-Body 引力数据 (Hard Mode)。
    特点：
    1. 物理计算连续 (dt小，保证物理真实)。
    2. 数据采样稀疏 (stride大，增加预测难度)。
    """
    # 清理旧数据，防止文件名混淆
    data_dir = "bouncing_balls_data"
    if os.path.exists(data_dir):
        shutil.rmtree(data_dir)
    os.makedirs(data_dir, exist_ok=True)
    # --- 初始化状态 ---
    # 随机初始化位置 (集中在中间，防止飞出去)
    pos = np.random.rand(num_balls, 2) * [width / 2, height / 2] + [width / 4, height / 4]
    # 初始化速度 (给一个旋转的切向速度，形成轨道)
    vel = (np.random.rand(num_balls, 2) - 0.5) * 4.0
    # 随机质量 (大小不同) -> 视觉上对应不同大小的球
    # 这是 KAN 发挥作用的关键：它需要通过视觉大小推测质量
    mass = np.random.rand(num_balls) * 5 + 1  # 1 ~ 6
    radius_base = 5
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]
    gt_positions = []
    # 物理参数
    G = 5.0
    dt = 0.5  # 物理模拟的时间步长
    # 【必杀技】采样步长 (Stride)
    # 物理每跑 1 步，我们不存。
    # 物理每跑 5 步，我们存 1 次。
    # 这意味着模型需要预测未来 5*dt 时间后的位置，轨迹是非线性的。
    stride = 5

    print(f"Generating {num_frames} physics steps, saving every {stride} steps...")
    for t in range(num_frames):
        # ==========================================
        # 1. 物理引擎部分 (必须每一步都跑，不能跳过)
        # ==========================================
        acceleration = np.zeros_like(pos)
        # 计算 N-Body 引力 (O(N^2) 交互)
        for i in range(num_balls):
            for j in range(num_balls):
                if i != j:
                    r_vec = pos[j] - pos[i]
                    dist = np.linalg.norm(r_vec) + 2.0  # 软化因子加大，防止弹飞
                    # F = G * m_i * m_j / r^2
                    # a_i = F / m_i = G * m_j / r^2
                    force_mag = G * mass[j] / (dist ** 2)
                    direction = r_vec / dist
                    acceleration[i] += direction * force_mag
        # 积分
        vel += acceleration * dt
        pos += vel * dt
        # 边界反弹 (防止球飞出视野导致 DETR 抓瞎)
        for i in range(num_balls):
            if pos[i, 0] < 0:
                pos[i, 0] = 0
                vel[i, 0] *= -1.0
            if pos[i, 0] > width:
                pos[i, 0] = width
                vel[i, 0] *= -1.0
            if pos[i, 1] < 0:
                pos[i, 1] = 0
                vel[i, 1] *= -1.0
            if pos[i, 1] > height:
                pos[i, 1] = height
                vel[i, 1] *= -1.0

        # ==========================================
        # 2. 数据采样部分 (关键修改：必杀技)
        # ==========================================
        if t % stride == 0:
            # 记录位置
            gt_positions.append(pos.copy())

            # 绘制图片
            img = Image.new('RGB', (width, height), (0, 0, 0))
            draw = ImageDraw.Draw(img)
            for i in range(num_balls):
                # 视觉大小与质量挂钩
                r = int(radius_base * np.sqrt(mass[i]))
                p = pos[i]
                draw.ellipse(
                    (p[0] - r, p[1] - r, p[0] + r, p[1] + r),
                    fill=colors[i % 5], outline=None
                )
            # 文件名依然用 t，方便知道物理时间跨度
            img.save(f"bouncing_balls_data/frame_{t:04d}.jpg")

    # 保存真值
    np.save("bouncing_balls_data/gt_positions.npy", np.array(gt_positions))
    np.save("bouncing_balls_data/masses.npy", mass)
    print(f"✅ Data Generated! Saved {len(gt_positions)} frames (from {num_frames} simulation steps).")
    print(f"👉 Now run 'python 2_process_sequence.py' to extract features from these new images.")


if __name__ == "__main__":
    generate_nbody_data()