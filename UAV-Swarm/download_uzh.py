import os
import time
import requests
import zipfile
import shutil
from tqdm import tqdm


def download_file(url, save_path, retries=3, timeout=30):
    """
    Robust downloader:
      - HTTPS + redirects
      - accepts 200/206
      - resume if partial file exists
      - retries on transient errors
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0"}

    for attempt in range(1, retries + 1):
        try:
            resume_pos = os.path.getsize(save_path) if os.path.exists(save_path) else 0
            req_headers = dict(headers)
            if resume_pos > 0:
                req_headers["Range"] = f"bytes={resume_pos}-"

            with requests.Session() as s:
                resp = s.get(
                    url,
                    headers=req_headers,
                    stream=True,
                    timeout=timeout,
                    allow_redirects=True,
                )

            if resp.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {resp.status_code}")

            # total size for progress bar (best-effort)
            content_len = resp.headers.get("content-length")
            total_size = int(content_len) + resume_pos if content_len else None

            # If server ignored Range and returned 200, restart download
            mode = "ab" if (resp.status_code == 206 and resume_pos > 0) else "wb"
            if mode == "wb":
                resume_pos = 0

            print(f"⬇️ Downloading {os.path.basename(save_path)} ...")
            with open(save_path, mode) as f, tqdm(
                    total=total_size, initial=resume_pos, unit="iB", unit_scale=True
            ) as bar:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    bar.update(len(chunk))
            return True

        except Exception as e:
            print(f"⚠️ Download failed (attempt {attempt}/{retries}): {e}")
            if attempt < retries:
                time.sleep(2 * attempt)

    return False


def safe_extract(zip_path, extract_to):
    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_to)
        return True
    except zipfile.BadZipFile:
        return False


def setup_uzh_sequence():
    # === Target sequence ===
    seq_name = "indoor_forward_5_snapdragon"
    data_root = "data"
    final_dir = os.path.join(data_root, seq_name)
    os.makedirs(data_root, exist_ok=True)

    # === UPDATED URLs (current hosting) ===
    # Prefer the single bundle that already contains groundtruth.txt
    with_gt_url = (
        "https://rpg.ifi.uzh.ch/datasets/uzh-fpv-newer-versions/v3/"
        "indoor_forward_5_snapdragon_with_gt.zip"
    )
    # Fallback GT zip (contains indoor_forward_5/groundtruth.txt typically)
    gt_fallback_url = (
        "https://rpg.ifi.uzh.ch/datasets/uzh-fpv-newer-versions/raw/indoor_forward_5.zip"
    )

    print(f"🎯 Target Sequence: {seq_name}")
    print(f"📂 Data Directory: {final_dir}")

    # ------------------------------------------------------------------
    # [1/3] Get sequence (prefer *_with_gt.zip)
    # ------------------------------------------------------------------
    if not os.path.exists(final_dir):
        print("\n[1/3] Checking / Downloading sequence bundle...")
        zip_bundle = os.path.join(data_root, "indoor_forward_5_snapdragon_with_gt.zip")

        if not os.path.exists(zip_bundle):
            ok = download_file(with_gt_url, zip_bundle)
            if not ok:
                print("\n❌ 自动下载(with_gt)失败。你可以手动下载这个文件：")
                print(with_gt_url)
                print(f"并保存为：{zip_bundle}")
                print("然后重新运行脚本。")
                return

        print("📦 Extracting sequence bundle...")
        if not safe_extract(zip_bundle, data_root):
            print("❌ Zip file corrupted. Please delete and re-download.")
            return
        os.remove(zip_bundle)

    # Sometimes zips contain nested folder names; normalize if needed
    if not os.path.exists(final_dir):
        # Try to locate a folder that startswith seq_name under data_root
        candidates = [
            os.path.join(data_root, d)
            for d in os.listdir(data_root)
            if os.path.isdir(os.path.join(data_root, d)) and d.startswith(seq_name)
        ]
        if len(candidates) == 1:
            shutil.move(candidates[0], final_dir)

    if os.path.exists(final_dir):
        print("✅ Image folder exists.")
    else:
        print("❌ Expected sequence folder not found after extraction.")
        print("   Please check what was extracted under ./data and adjust accordingly.")
        return

    # ------------------------------------------------------------------
    # [2/3] Ensure groundtruth.txt exists; if not, fallback download
    # ------------------------------------------------------------------
    gt_file_path = os.path.join(final_dir, "groundtruth.txt")
    if os.path.exists(gt_file_path):
        print("\n[2/3] ✅ groundtruth.txt exists (bundle already includes GT).")
        print("\n🎉 Setup Complete! You can now run ./run.sh")
        return

    print("\n[2/3] groundtruth.txt missing. Fallback: download GT package...")
    zip_gt = os.path.join(data_root, "indoor_forward_5_gt_fallback.zip")
    if not os.path.exists(zip_gt):
        ok = download_file(gt_fallback_url, zip_gt)
        if not ok:
            print("\n❌ 自动下载(GT fallback)失败。请手动下载：")
            print(gt_fallback_url)
            print(f"并保存为：{zip_gt}")
            return

    print("📦 Extracting Ground Truth fallback zip...")
    if not safe_extract(zip_gt, data_root):
        print("❌ GT Zip file corrupted. Please delete and re-download.")
        return

    # ------------------------------------------------------------------
    # [3/3] Merge GT into final_dir
    # ------------------------------------------------------------------
    print("\n[3/3] Merging Ground Truth...")
    found_gt = None
    for root, _, files in os.walk(data_root):
        if "groundtruth.txt" in files and os.path.abspath(root) != os.path.abspath(final_dir):
            found_gt = os.path.join(root, "groundtruth.txt")
            break

    if not found_gt:
        print("❌ groundtruth.txt not found after extracting fallback zip.")
        print("   Please inspect ./data to locate it manually.")
        return

    shutil.move(found_gt, gt_file_path)
    print(f"✅ Moved groundtruth.txt to {final_dir}")

    # Cleanup: remove extracted fallback directories (best-effort)
    for d in os.listdir(data_root):
        p = os.path.join(data_root, d)
        if os.path.isdir(p) and d.startswith("indoor_forward_5") and p != final_dir:
            shutil.rmtree(p, ignore_errors=True)

    if os.path.exists(zip_gt):
        os.remove(zip_gt)

    print("\n🎉 Setup Complete! You can now run ./run.sh")


if __name__ == "__main__":
    setup_uzh_sequence()