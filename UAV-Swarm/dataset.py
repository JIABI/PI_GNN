import os
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from scipy.interpolate import interp1d


def infer_time_scale_factor(dt_raw_median: float) -> float:
    """
    Infer timestamp unit from median dt.
    Returns factor to convert dt_raw -> seconds.
    Heuristic:
      - ns: median > 1e6  (e.g., 1e7 ~ 10ms in ns)
      - us: median > 1e3  (e.g., 1e4 ~ 10ms in us)
      - else: assume seconds
    """
    if dt_raw_median > 1e6:
        return 1e-9  # ns -> s
    if dt_raw_median > 1e3:
        return 1e-6  # us -> s
    return 1.0      # already seconds


class UzhFpvDataset(Dataset):
    """
    baseline mode (return_context=False):
        returns 6 items:
            (img, x, v, x_next, v_next, dt)

    physics mode (return_context=True):
        returns 8 items:
            (img, x, v, x_next, v_next, dt, x_tgt, b3)
        where:
            x_tgt: receding-horizon target mean_{k=1..K} x_{t+k}
            b3: body z-axis in world frame (thrust direction) at current step
    """

    def __init__(self, root_dir="data", return_context=False, horizon_k=10):
        self.root_dir = root_dir
        self.return_context = bool(return_context)
        self.horizon_k = int(horizon_k)

        self.img_dir = os.path.join(root_dir, "img")
        if not os.path.exists(root_dir):
            raise FileNotFoundError(f"Root dir not found: {root_dir}")

        possible_files = ["left_images.txt", "images.txt", "right_images.txt"]
        img_txt_path = None
        for fname in possible_files:
            p = os.path.join(root_dir, fname)
            if os.path.exists(p):
                img_txt_path = p
                print(f"📄 Found image list: {fname}")
                break
        if img_txt_path is None:
            raise FileNotFoundError(f"Could not find image list in {root_dir} (left_images.txt / images.txt / right_images.txt)")

        df = pd.read_csv(img_txt_path, sep=r"\s+", header=None, comment="#")
        if df.shape[1] == 3:
            df.columns = ["id", "timestamp", "name"]
        elif df.shape[1] == 2:
            df.columns = ["timestamp", "name"]
        else:
            df.rename(columns={1: "timestamp", df.shape[1] - 1: "name"}, inplace=True)

        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        self.images_df = df

        gt_path = os.path.join(root_dir, "groundtruth.txt")
        if not os.path.exists(gt_path):
            raise FileNotFoundError(f"groundtruth.txt not found in {root_dir}")

        gt = pd.read_csv(gt_path, sep=r"\s+", header=None, comment="#")
        gt = gt.iloc[:, :8]
        gt.columns = ["timestamp", "tx", "ty", "tz", "qx", "qy", "qz", "qw"]
        gt["timestamp"] = pd.to_numeric(gt["timestamp"], errors="coerce")
        gt = gt.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        self.gt_df = gt

        self.data, self.dt_factor = self._sync_data()

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        print(f"✅ Dataset Loaded. Valid frames: {len(self.data)}")
        print(f"🕒 Timestamp dt scale factor (raw->seconds): {self.dt_factor:g}")

    def _sync_data(self):
        img_ts_raw = self.images_df["timestamp"].values.astype(np.float64)
        gt_ts_raw = self.gt_df["timestamp"].values.astype(np.float64)

        # infer dt scale from image timestamps
        dt_raw = np.diff(img_ts_raw)
        dt_raw = dt_raw[dt_raw > 0]
        if len(dt_raw) == 0:
            raise ValueError("Invalid timestamps: cannot compute positive dt.")
        dt_raw_median = float(np.median(dt_raw))
        factor = infer_time_scale_factor(dt_raw_median)

        img_ts = (img_ts_raw * factor).astype(np.float64)
        gt_ts = (gt_ts_raw * factor).astype(np.float64)

        # interpolate position at image timestamps
        pos_interp = interp1d(
            gt_ts,
            self.gt_df[["tx", "ty", "tz"]].values.astype(np.float64),
            axis=0,
            bounds_error=False,
            fill_value="extrapolate",
        )
        interp_pos = pos_interp(img_ts).astype(np.float32)

        # interpolate orientation using SLERP
        gt_quats = self.gt_df[["qx", "qy", "qz", "qw"]].values.astype(np.float64)
        gt_rots = R.from_quat(gt_quats)
        slerp = Slerp(gt_ts, gt_rots)

        valid_mask = (img_ts >= gt_ts.min()) & (img_ts <= gt_ts.max())
        interp_quat = np.zeros((len(img_ts), 4), dtype=np.float32)
        interp_quat[:, 3] = 1.0  # identity default
        if valid_mask.any():
            interp_quat[valid_mask] = slerp(img_ts[valid_mask]).as_quat().astype(np.float32)

        # compute b3 = R(q)*e3
        # invalid frames use [0,0,1]
        b3 = np.zeros((len(img_ts), 3), dtype=np.float32)
        b3[:, 2] = 1.0
        if valid_mask.any():
            rot_valid = R.from_quat(interp_quat[valid_mask].astype(np.float64))
            e3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            b3_valid = rot_valid.apply(np.tile(e3, (valid_mask.sum(), 1)))
            b3[valid_mask] = b3_valid.astype(np.float32)

        # dt in seconds for each frame (to next frame), last repeats
        dt_sec = np.diff(img_ts).astype(np.float32)
        dt_sec = np.maximum(dt_sec, 1e-4)  # avoid zero
        dt_sec = np.concatenate([dt_sec, dt_sec[-1:]], axis=0)

        # velocity estimate using dt in seconds
        dt_pair = np.maximum(np.diff(img_ts), 1e-6).astype(np.float64)
        d_pos = np.diff(interp_pos.astype(np.float64), axis=0)
        raw_vel = (d_pos / dt_pair[:, None]).astype(np.float32)
        vel = np.vstack((raw_vel[0], raw_vel)).astype(np.float32)

        synced = []
        for i in range(len(self.images_df)):
            synced.append(
                {
                    "timestamp": float(img_ts[i]),
                    "dt": float(dt_sec[i]),
                    "image_name": self.images_df.iloc[i]["name"],
                    "x": interp_pos[i],
                    "v": vel[i],
                    "q": interp_quat[i],
                    "b3": b3[i],
                }
            )
        return synced, factor

    def __len__(self):
        return len(self.data) - 1

    def _load_img(self, name: str):
        name = str(name)
        if name.startswith("img/"):
            path = os.path.join(self.root_dir, name)
        else:
            path = os.path.join(self.img_dir, name)
        img = Image.open(path).convert("RGB")
        return self.transform(img)

    def __getitem__(self, idx):
        curr = self.data[idx]
        nxt = self.data[idx + 1]

        img = self._load_img(curr["image_name"])

        x = torch.tensor(curr["x"], dtype=torch.float32)
        v = torch.tensor(curr["v"], dtype=torch.float32)
        x_next = torch.tensor(nxt["x"], dtype=torch.float32)
        v_next = torch.tensor(nxt["v"], dtype=torch.float32)
        dt = torch.tensor(curr["dt"], dtype=torch.float32)

        if not self.return_context:
            return img, x, v, x_next, v_next, dt

        # receding-horizon target (mean future positions)
        K = self.horizon_k
        end = min(idx + 1 + K, len(self.data))
        xs = np.stack([self.data[j]["x"] for j in range(idx + 1, end)], axis=0)  # [K',3]
        x_tgt = torch.tensor(xs.mean(axis=0), dtype=torch.float32)

        b3 = torch.tensor(curr["b3"], dtype=torch.float32)

        return img, x, v, x_next, v_next, dt, x_tgt, b3


def get_dataloader(
    batch_size=32,
    shuffle=True,
    num_workers=4,
    return_context=False,
    horizon_k=10,
):
    ds = UzhFpvDataset(root_dir="data", return_context=return_context, horizon_k=horizon_k)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True)
