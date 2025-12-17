import torch

import torch.nn as nn

import torch.optim as optim

import os

import argparse  # <--- 新增

import numpy as np

from tqdm import tqdm

# 引用你的模块

from gnn import VisionPhysicsWorldModel


def load_data(path="bouncing_balls_data/processed_dataset.pt"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found at {path}. Please run Step 2 first.")

    dataset = torch.load(path)
    return dataset[:40]


def train_one_epoch(model, optimizer, data, device):
    model.train()
    total_loss = 0
    # 增加 Rollout 步数
    ROLLOUT_STEPS = 5
    # 注意循环范围要减去 rollout_steps
    for i in range(len(data) - ROLLOUT_STEPS):
        # 初始化状态
        sample_0 = data[i]
        x_current = sample_0['x'].to(device).float()
        v_current = sample_0['v'].to(device).float()
        z_current = sample_0['z'].to(device).float()
        loss_sequence = 0
        for k in range(1, ROLLOUT_STEPS + 1):
            # 获取未来第 k 步的真值
            sample_target = data[i + k]
            x_gt = sample_target['x'].to(device).float()
            v_gt = sample_target['v'].to(device).float()
            # 预测一步
            # 注意：这里的输入是上一步的“预测值”，而不是真值！
            x_pred, v_pred = model(x_current, v_current, z_current, dt=1.0)
            # 累加 Loss
            loss_sequence += nn.MSELoss()(x_pred, x_gt)
            # 更新当前状态，准备下一次预测
            x_current = x_pred
            v_current = v_pred
            # z 保持不变
        optimizer.zero_grad()
        loss_sequence.backward()
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss_sequence.item()
    return total_loss / (len(data) - ROLLOUT_STEPS)


def main():
    # 1. 定义命令行参数解析器

    parser = argparse.ArgumentParser(description="Train Physics World Model")

    parser.add_argument('--model_type', type=str, required=True,

                        choices=['baseline_mlp', 'ours_mlp', 'ours_kan'],

                        help="Choose the model architecture")

    parser.add_argument('--epochs', type=int, default=100, help="Number of training epochs")

    parser.add_argument('--lr', type=float, default=1e-3, help="Learning rate")

    parser.add_argument('--save_dir', type=str, default="results", help="Directory to save logs and models")

    args = parser.parse_args()

    # 2. 设置环境

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Using device: {device}")

    # 准备保存目录

    os.makedirs(args.save_dir, exist_ok=True)

    # 3. 加载数据

    dataset = load_data()

    print(f"Dataset loaded. Length: {len(dataset)}")

    # 4. 初始化模型

    print(f"Initializing model: {args.model_type}")

    model = VisionPhysicsWorldModel(model_type=args.model_type).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    # 5. 训练循环

    loss_history = []

    pbar = tqdm(range(args.epochs), desc=f"Training {args.model_type}")

    for epoch in pbar:
        avg_loss = train_one_epoch(model, optimizer, dataset, device)

        loss_history.append(avg_loss)

        scheduler.step()

        pbar.set_postfix({"Loss": f"{avg_loss:.6f}"})

    # 6. 保存结果

    # 保存模型权重

    model_path = os.path.join(args.save_dir, f"model_{args.model_type}.pth")

    torch.save(model.state_dict(), model_path)

    # 保存 Loss 数据 (用于后续对比画图)

    loss_path = os.path.join(args.save_dir, f"loss_{args.model_type}.npy")

    np.save(loss_path, np.array(loss_history))

    print(f"✅ Training done. Model saved to {model_path}")

    print(f"📊 Loss history saved to {loss_path}")


if __name__ == "__main__":
    main()
