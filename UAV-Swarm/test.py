import numpy as np
from scipy.spatial.transform import Rotation as R

GT_PATH = "/home/ubuntu/PycharmProjects/PI_GNN/UAV-Swarm/data/groundtruth.txt"
IMU_PATH = "/home/ubuntu/PycharmProjects/PI_GNN/UAV-Swarm/data/imu.txt"


def load_groundtruth(path):
    # groundtruth.txt: timestamp tx ty tz qx qy qz qw
    data = np.loadtxt(path, dtype=np.float64)
    t = data[:, 0]
    x = data[:, 1:4]
    q = data[:, 4:8]  # (qx,qy,qz,qw)
    return t, x, q


def load_imu(path):
    # imu.txt: timestamp wx wy wz ax ay az   (你的文件通常是这样；如列数不同自行调整)
    data = np.loadtxt(path, dtype=np.float64)
    t = data[:, 0]
    a = data[:, -3:]  # 取最后三列当 accel（稳妥）
    return t, a


def interp_vec(t_src, y_src, t_tgt):
    # 逐维线性插值
    y_tgt = np.zeros((len(t_tgt), y_src.shape[1]), dtype=np.float64)
    for k in range(y_src.shape[1]):
        y_tgt[:, k] = np.interp(t_tgt, t_src, y_src[:, k])
    return y_tgt


def main():
    t_gt, x_gt, q_gt = load_groundtruth(GT_PATH)
    t_imu, a_b = load_imu(IMU_PATH)

    # 1) a_num from GT position: second difference
    # a_num at indices 1..N-2
    dt1 = t_gt[1:-1] - t_gt[0:-2]
    dt2 = t_gt[2:] - t_gt[1:-1]
    # 为简化：用对称差分并用 dt_mid^2 近似（采样较均匀时足够）
    dt_mid = 0.5 * (dt1 + dt2)
    a_num = (x_gt[2:] - 2.0 * x_gt[1:-1] + x_gt[0:-2]) / (dt_mid[:, None] ** 2)
    t_a = t_gt[1:-1]
    q_a = q_gt[1:-1]  # 用中间时刻姿态

    # 2) IMU accel body -> world using GT quaternion at same timestamps
    a_b_at_ta = interp_vec(t_imu, a_b, t_a)

    # Rotation expects (x,y,z,w)
    rot = R.from_quat(q_a)
    a_w = rot.apply(a_b_at_ta)

    # 3) Compare IMU world accel vs a_num
    diff = a_w - a_num

    # 输出关键统计
    for name, arr in [
        ("a_num_z", a_num[:, 2]),
        ("a_w_z", a_w[:, 2]),
        ("diff_z", diff[:, 2]),
        ("||a_num||", np.linalg.norm(a_num, axis=1)),
        ("||a_w||", np.linalg.norm(a_w, axis=1)),
        ("||diff||", np.linalg.norm(diff, axis=1)),
    ]:
        print(
            f"{name:8s}: mean={arr.mean(): .4f}  median={np.median(arr): .4f}  p10={np.quantile(arr, 0.1): .4f}  p90={np.quantile(arr, 0.9): .4f}")

    print("\nInterpretation:")
    print("If diff_z mean/median is about +9.8 -> subtract +g.")
    print("If diff_z mean/median is about -9.8 -> subtract -g.")
    print("If diff_z near 0 -> already gravity-compensated or both share same convention.")


if __name__ == "__main__":
    main()