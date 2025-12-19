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
    Heuristic: infer unit scale to seconds.
    - ns: median dt > 1e5  -> 1e-9
    - us: median dt > 1e2  -> 1e-6
    - ms: median dt > 1    -> 1e-3
    - else: seconds
    """
    if dt_raw_median <= 0:
        return 1.0
    if dt_raw_median > 1e5:
        return 1e-9
    if dt_raw_median > 1e2:
        return 1e-6
    if dt_raw_median > 1.0:
        return 1e-3
    return 1.0


def _read_image_list_txt(path: str) -> pd.DataFrame:
    """
    Common formats:
      - id timestamp filename
      - timestamp filename
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, comment="#", engine="python")
    if df.shape[1] == 3:
        df.columns = ["id", "timestamp", "name"]
    elif df.shape[1] == 2:
        df.columns = ["timestamp", "name"]
    else:
        # Fallback: assume first numeric is timestamp, last is name
        df = df.rename(columns={0: "timestamp", df.shape[1] - 1: "name"})

    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df


def _read_groundtruth_txt(path: str) -> pd.DataFrame:
    """
    Expected:
      timestamp tx ty tz qx qy qz qw
    Quaternion order here is (x,y,z,w) consistent with scipy.
    """
    gt = pd.read_csv(path, sep=r"\s+", header=None, comment="#", engine="python")
    gt = gt.iloc[:, :8]
    gt.columns = ["timestamp", "tx", "ty", "tz", "qx", "qy", "qz", "qw"]
    for c in gt.columns:
        gt[c] = pd.to_numeric(gt[c], errors="coerce")
    gt = gt.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return gt


def _read_imu_txt(path: str) -> pd.DataFrame:
    """
    Your imu.txt sample:
      # timestamp ang_vel_x ang_vel_y ang_vel_z lin_acc_x lin_acc_y lin_acc_z
      0 <timestamp> wx wy wz ax ay az

    So support:
      - (id, timestamp, wx, wy, wz, ax, ay, az)  [8 cols]
      - (timestamp, wx, wy, wz, ax, ay, az)      [7 cols]
    """
    imu = pd.read_csv(path, sep=r"\s+", header=None, comment="#", engine="python")
    imu = imu.dropna(axis=1, how="all")

    if imu.shape[1] >= 8:
        c0 = pd.to_numeric(imu.iloc[:, 0], errors="coerce")
        if c0.notna().all() and (c0.astype(np.int64).astype(float) == c0).all():
            imu = imu.iloc[:, :8]
            imu.columns = ["id", "timestamp", "wx", "wy", "wz", "ax", "ay", "az"]
        else:
            imu = imu.iloc[:, :7]
            imu.columns = ["timestamp", "wx", "wy", "wz", "ax", "ay", "az"]
    elif imu.shape[1] == 7:
        imu.columns = ["timestamp", "wx", "wy", "wz", "ax", "ay", "az"]
    else:
        raise ValueError(f"Unexpected imu.txt columns: {imu.shape[1]} (need >=7)")

    for c in ["timestamp", "wx", "wy", "wz", "ax", "ay", "az"]:
        imu[c] = pd.to_numeric(imu[c], errors="coerce")
    imu = imu.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return imu


def _finite_diff_vel(pos: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """
    Simple forward difference with dt guard.
    pos: [N,3], ts: [N]
    """
    if len(pos) < 2:
        return np.zeros_like(pos, dtype=np.float32)
    dt = np.diff(ts).astype(np.float64)
    dt = np.maximum(dt, 1e-6)
    dpos = np.diff(pos.astype(np.float64), axis=0)
    v_mid = (dpos / dt[:, None]).astype(np.float32)
    vel = np.vstack((v_mid[0], v_mid)).astype(np.float32)
    return vel


class UzhFpvDataset(Dataset):
    """
    Outputs:
      - return_context=False:
          (img, x, v, x_next, v_next, dt)                                   [6]

      - return_context=True, return_imu=False:
          (img, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H)              [10]

      - return_context=True, return_imu=True:
          (img, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H, a_imu_w, w_imu_b) [12]

    IMU convention used here (validated by your debug):
      a_imu_w = R_wb * a_imu_body - g_world
    """

    def __init__(
        self,
        root_dir="data",
        return_context=False,
        horizon_k=10,
        rollout_steps=5,
        return_imu=False,
        load_images=True,
        image_side="left",
        gravity= 9.81,
        acc_clip=80.0,
        drop_to_valid=True,
        verbose_sync=True,
    ):
        self.root_dir = root_dir
        self.return_context = bool(return_context)
        self.horizon_k = int(horizon_k)
        self.rollout_steps = int(rollout_steps)
        self.return_imu = bool(return_imu)
        self.load_images = bool(load_images)
        self.image_side = str(image_side).lower()
        self.gravity = float(gravity)
        self.acc_clip = float(acc_clip)
        self.drop_to_valid = bool(drop_to_valid)
        self.verbose_sync = bool(verbose_sync)

        img_txt = "left_images.txt" if self.image_side == "left" else "right_images.txt"
        img_txt_path = os.path.join(root_dir, img_txt)
        gt_path = os.path.join(root_dir, "groundtruth.txt")
        imu_path = os.path.join(root_dir, "imu.txt")

        if not os.path.exists(img_txt_path):
            raise FileNotFoundError(f"{img_txt} not found in {root_dir}")
        if not os.path.exists(gt_path):
            raise FileNotFoundError(f"groundtruth.txt not found in {root_dir}")
        if self.return_imu and (not os.path.exists(imu_path)):
            raise FileNotFoundError(f"imu.txt not found in {root_dir} (return_imu=True)")

        self.images_df = _read_image_list_txt(img_txt_path)
        self.gt_df = _read_groundtruth_txt(gt_path)
        self.imu_df = _read_imu_txt(imu_path) if self.return_imu else None

        self.data = self._sync_data()

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return max(0, len(self.data) - 1)

    def _load_img(self, name: str) -> torch.Tensor:
        img_path = os.path.join(self.root_dir, "images", name)
        if not os.path.exists(img_path):
            img_path = os.path.join(self.root_dir, name)
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            return self.transform(im)

    def _sync_data(self):
        # Image timestamps -> seconds
        img_ts_raw = self.images_df["timestamp"].values.astype(np.float64)
        img_factor = infer_time_scale_factor(float(np.median(np.diff(img_ts_raw))) if len(img_ts_raw) > 2 else 0.0)
        img_ts = img_ts_raw * img_factor
        self.images_df["timestamp_sec"] = img_ts

        # GT timestamps -> seconds
        gt_ts_raw = self.gt_df["timestamp"].values.astype(np.float64)
        gt_factor = infer_time_scale_factor(float(np.median(np.diff(gt_ts_raw))) if len(gt_ts_raw) > 2 else 0.0)
        gt_ts = gt_ts_raw * gt_factor

        valid = (img_ts >= gt_ts.min()) & (img_ts <= gt_ts.max())
        if not valid.any():
            raise RuntimeError("No overlap between image and groundtruth timestamps. Check units.")

        if self.drop_to_valid:
            idxs = np.where(valid)[0]
            self.images_df = self.images_df.iloc[idxs].reset_index(drop=True)
            img_ts = img_ts[idxs]

        if self.verbose_sync:
            print(f"[sync] img_ts: {img_ts.min():.6f} {img_ts.max():.6f} (factor={img_factor:g})")
            print(f"[sync] gt_ts : {gt_ts.min():.6f} {gt_ts.max():.6f} (factor={gt_factor:g})")
            print(f"[sync] N_img_valid={len(img_ts)}")

        # Interpolate position
        gt_pos = self.gt_df[["tx", "ty", "tz"]].values.astype(np.float64)
        pos_interp = interp1d(gt_ts, gt_pos, axis=0, fill_value="extrapolate", bounds_error=False)
        x = pos_interp(img_ts).astype(np.float32)

        # Interpolate orientation (slerp)
        gt_quat = self.gt_df[["qx", "qy", "qz", "qw"]].values.astype(np.float64)
        rot_gt = R.from_quat(gt_quat)
        slerp = Slerp(gt_ts, rot_gt)
        rot_img = slerp(img_ts)
        quat_img = rot_img.as_quat().astype(np.float32)

        # b3 = R * e3
        e3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        b3 = rot_img.apply(np.tile(e3, (len(img_ts), 1))).astype(np.float32)

        # dt per frame
        dt = np.diff(img_ts).astype(np.float32)
        dt = np.maximum(dt, 1e-4)
        dt = np.concatenate([dt, dt[-1:]], axis=0)

        # Velocity from GT positions
        v = _finite_diff_vel(x, img_ts)

        # Optional IMU sync
        imu_w = None
        imu_a_w = None
        if self.return_imu and self.imu_df is not None:
            imu_ts_raw = self.imu_df["timestamp"].values.astype(np.float64)
            imu_factor = infer_time_scale_factor(float(np.median(np.diff(imu_ts_raw))) if len(imu_ts_raw) > 2 else 0.0)
            imu_ts = imu_ts_raw * imu_factor

            w_raw = self.imu_df[["wx", "wy", "wz"]].values.astype(np.float64)
            a_raw = self.imu_df[["ax", "ay", "az"]].values.astype(np.float64)

            w_interp = interp1d(imu_ts, w_raw, axis=0, fill_value="extrapolate", bounds_error=False)
            a_interp = interp1d(imu_ts, a_raw, axis=0, fill_value="extrapolate", bounds_error=False)

            imu_w = w_interp(img_ts).astype(np.float32)      # body gyro
            imu_a_b = a_interp(img_ts).astype(np.float32)    # body accel as recorded in file

            # Validated by your DBG: a_imu_world = R*a_body - g
            g_world = np.array([0.0, 0.0, self.gravity], dtype=np.float32)
            imu_a_w = rot_img.apply(imu_a_b.astype(np.float64)).astype(np.float32)-g_world[None, :]

            if self.acc_clip > 0:
                imu_a_w = np.clip(imu_a_w, -self.acc_clip, self.acc_clip)

            if self.verbose_sync:
                print(f"[sync] imu_ts: {imu_ts.min():.6f} {imu_ts.max():.6f} (factor={imu_factor:g})")
                print(f"[sync] imu a_world z-mean={float(np.mean(imu_a_w[:,2])):.4f} | ||a|| mean={float(np.mean(np.linalg.norm(imu_a_w, axis=1))):.4f}")

        synced = []
        for i in range(len(self.images_df)):
            row = {
                "timestamp": float(img_ts[i]),
                "dt": float(dt[i]),
                "image_name": self.images_df.iloc[i]["name"],
                "x": x[i],
                "v": v[i],
                "q": quat_img[i],
                "b3": b3[i],
            }
            if self.return_imu and imu_w is not None and imu_a_w is not None:
                row["imu_w"] = imu_w[i]
                row["imu_a_world"] = imu_a_w[i]
            synced.append(row)

        return synced

    def __getitem__(self, idx):
        curr = self.data[idx]
        nxt = self.data[idx + 1]

        img = self._load_img(curr["image_name"]) if self.load_images else torch.zeros(3, 224, 224, dtype=torch.float32)

        x = torch.tensor(curr["x"], dtype=torch.float32)
        v = torch.tensor(curr["v"], dtype=torch.float32)
        x_next = torch.tensor(nxt["x"], dtype=torch.float32)
        v_next = torch.tensor(nxt["v"], dtype=torch.float32)
        dt = torch.tensor(curr["dt"], dtype=torch.float32)

        if not self.return_context:
            return img, x, v, x_next, v_next, dt

        # x_tgt: mean of next K positions
        K = max(1, int(self.horizon_k))
        j1 = min(len(self.data) - 1, idx + K)
        xs = [self.data[j]["x"] for j in range(idx + 1, j1 + 1)]
        x_tgt = torch.tensor(np.mean(np.stack(xs, axis=0), axis=0), dtype=torch.float32)

        b3 = torch.tensor(curr["b3"], dtype=torch.float32)

        # rollout endpoint GT
        H = max(1, int(self.rollout_steps))
        idxH = min(len(self.data) - 1, idx + H)
        x_H = torch.tensor(self.data[idxH]["x"], dtype=torch.float32)
        v_H = torch.tensor(self.data[idxH]["v"], dtype=torch.float32)

        if not self.return_imu:
            return img, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H

        a_imu_w = torch.tensor(curr.get("imu_a_world", np.zeros(3, dtype=np.float32)), dtype=torch.float32)
        w_imu_b = torch.tensor(curr.get("imu_w", np.zeros(3, dtype=np.float32)), dtype=torch.float32)
        return img, x, v, x_next, v_next, dt, x_tgt, b3, x_H, v_H, a_imu_w, w_imu_b


def get_dataloader(
    batch_size=32,
    shuffle=True,
    num_workers=4,
    return_context=False,
    horizon_k=10,
    rollout_steps=5,
    return_imu=False,
    load_images=True,
    image_side="left",
    root_dir="data",
    pin_memory=True,
    persistent_workers=False,
    drop_to_valid=True,
    verbose_sync=True,
):
    ds = UzhFpvDataset(
        root_dir=root_dir,
        return_context=return_context,
        horizon_k=horizon_k,
        rollout_steps=rollout_steps,
        return_imu=return_imu,
        load_images=load_images,
        image_side=image_side,
        drop_to_valid=drop_to_valid,
        verbose_sync=verbose_sync,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(persistent_workers if num_workers > 0 else False),
    )
