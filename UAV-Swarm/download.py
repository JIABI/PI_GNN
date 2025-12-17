import os
import requests
import zipfile
import shutil
from tqdm import tqdm


def download_file(url, save_path):
    print(f"⬇️ Downloading {save_path}...")
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(url, headers=headers, stream=True)
    if response.status_code != 200:
        raise Exception(f"Failed to download {url}, status code {response.status_code}")
    total_size = int(response.headers.get('content-length', 0))
    with open(save_path, 'wb') as file, tqdm(total=total_size, unit='iB', unit_scale=True) as bar:
        for data in response.iter_content(chunk_size=1024):
            bar.update(file.write(data))


def download_uzh_sequence():
    # 目标序列: Indoor Forward 5 (Medium Difficulty, Public GT)
    seq_name = "indoor_forward_5_snapdragon"
    gt_name = "indoor_forward_5_gt"
    base_url = "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/sequences"
    snap_url = f"{base_url}/{seq_name}.zip"
    gt_url = f"{base_url}/{gt_name}.zip"
    data_root = "data"
    target_dir = os.path.join(data_root, seq_name)
    os.makedirs(data_root, exist_ok=True)
    # 1. 下载 Snapdragon 数据 (Images + IMU)
    zip_snap = os.path.join(data_root, f"{seq_name}.zip")
    if not os.path.exists(target_dir):
        if not os.path.exists(zip_snap):
            download_file(snap_url, zip_snap)
        print("📦 Extracting Snapdragon data...")
        with zipfile.ZipFile(zip_snap, 'r') as zip_ref:
            zip_ref.extractall(data_root)
        os.remove(zip_snap)
    # 2. 下载 Ground Truth 数据 (Pose)
    # GT 通常很小，是一个 txt 文件
    zip_gt = os.path.join(data_root, f"{gt_name}.zip")
    gt_file_path = os.path.join(target_dir, "groundtruth.txt")
    if not os.path.exists(gt_file_path):
        if not os.path.exists(zip_gt):
            download_file(gt_url, zip_gt)
        print("📦 Extracting Ground Truth...")
        with zipfile.ZipFile(zip_gt, 'r') as zip_ref:
            zip_ref.extractall(data_root)  # 解压出来通常是一个单独的文件或文件夹
        # 整理 GT 文件位置
        # 有时候解压出来是 indoor_forward_5_gt/groundtruth.txt
        extracted_gt_folder = os.path.join(data_root, gt_name)
        if os.path.exists(extracted_gt_folder):
            src_gt = os.path.join(extracted_gt_folder, "groundtruth.txt")
            if os.path.exists(src_gt):
                shutil.move(src_gt, gt_file_path)
                print(f"✅ Moved groundtruth.txt to {target_dir}")
            shutil.rmtree(extracted_gt_folder)
        os.remove(zip_gt)

    print(f"✅ Dataset ready at: {target_dir}")


if __name__ == "__main__":
    download_uzh_sequence()