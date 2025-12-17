import matplotlib.pyplot as plt
import numpy as np
import os
import argparse
import glob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_dir', type=str, default="experiment_results")
    args = parser.parse_args()
    if not os.path.exists(args.result_dir):
        print(f"Directory {args.result_dir} does not exist.")
        return

    # 查找所有的 loss_*.npy 文件
    loss_files = glob.glob(os.path.join(args.result_dir, "loss_*.npy"))
    plt.figure(figsize=(10, 6))
    colors = {
        'baseline_mlp': 'gray',
        'ours_mlp': 'blue',
        'ours_kan': 'red'
    }
    for f in loss_files:
        # 从文件名解析 model_type
        filename = os.path.basename(f)
        model_type = filename.replace("loss_", "").replace(".npy", "")
        loss_data = np.load(f)
        # 确定样式
        color = colors.get(model_type, 'black')
        label = model_type.upper().replace("_", " ")
        linewidth = 3 if 'kan' in model_type else 2
        linestyle = '-' if 'kan' in model_type else '--'
        plt.plot(loss_data, label=label, color=color, linewidth=linewidth, linestyle=linestyle)

    plt.title("Physics World Model: Training Loss Comparison")
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.yscale("log")  # 对数坐标看细节
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    save_path = os.path.join(args.result_dir, "final_comparison.png")
    plt.savefig(save_path)
    print(f"✅ Comparison plot saved to {save_path}")
    # plt.show() # 如果在服务器上没屏幕，就注释掉这行


if __name__ == "__main__":
    main()