#!/usr/bin/env bash
set -euo pipefail
#python train_baseline.py --model baseline_mlp \
#  --epochs 20 --batch_size 64 --horizon_k 10 \
#  --rollout_steps 5 --lambda_roll 0.2 --roll_warmup_epochs 5 \
#  --lambda_vel 10 \
#  --data_root data --image_side right --num_workers 4 \
#  --save_name baseline_mlp_ctx.pt

#python train_baseline.py --model basic_kan \
#  --epochs 20 --batch_size 64 --horizon_k 10 \
#  --rollout_steps 5 --lambda_roll 0.2 --roll_warmup_epochs 5 \
#  --lambda_vel 10 \
#  --data_root data --image_side right --num_workers 4 \
#  --save_name baseline_kan_ctx.pt

# -------------------------
# Config
# -------------------------
DATA_ROOT="${DATA_ROOT:-data}"
CKPT_DIR="${CKPT_DIR:-checkpoints}"
RESULTS_DIR="${RESULTS_DIR:-results}"
META_DIR="${META_DIR:-meta}"           # store kernel scales etc.

# New physics ckpt name
SAVE_NAME="${SAVE_NAME:-physics_kan_v1.pt}"
TAG="${TAG:-v1}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "${CKPT_DIR}" "${RESULTS_DIR}" "${META_DIR}"

echo "[INFO] Training PhysicsKAN ${TAG} with IMU + auto kernel scales"
python train.py \
  --data_root "${DATA_ROOT}" \
  --return_imu \
  --epochs 20 \
  --batch_size 64 \
  --lr 5e-4 \
  --weight_decay 1e-4 \
  --horizon_k 10 \
  --rollout_steps 5 \
  --lambda_roll 0.2 \
  --roll_warmup_epochs 10 \
  --lambda_acc 0.3 \
  --lambda_vel 10 \
  --lambda_imu 0.01 \
  --imu_warmup_epochs 3 \
  --lambda_res 2e-2 \
  --lambda_ctrl 2e-4 \
  --lambda_data 1e-4 \
  \
  --res_max 10 \
  --thrust_max 25.0 \
  --lat_max 6.0 \
  \
  --auto_kernel_scales \
  --kernel_q 0.70 \
  --kernel_max_batches 200 \
  --kernel_d_clip 6.0 \
  --kernel_v_clip 6.0 \
  \
  --auto_kernel_scales \
  --kernel_q 0.70 \
  --kernel_d_clip 6.0 \
  --kernel_v_clip 6.0 \
  \
  --image_side left \
  --num_workers 4 \
  --save_dir "${CKPT_DIR}" \
  --save_name "${SAVE_NAME}" \
  --results_dir "${RESULTS_DIR}"

echo "[DONE] Saved ckpt: ${CKPT_DIR}/${SAVE_NAME}"
echo "[NOTE] When auto_kernel_scales is enabled, train.py prints d0/v0 in stdout."
echo "       Copy those values into eval OR (recommended) use the eval script below that reads a meta file."