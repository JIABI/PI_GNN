#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data}"

OUT_DIR="${OUT_DIR:-results_eval_v1}"

PLOT_DIR="${PLOT_DIR:-plots_v1}"

CKPT_PHYS="${CKPT_PHYS:-checkpoints/physics_kan_v1.pt}"

CKPT_MLP="${CKPT_MLP:-checkpoints/baseline_mlp_ctx.pt}"

CKPT_KAN="${CKPT_KAN:-checkpoints/baseline_kan_ctx.pt}"

# MUST MATCH TRAINING (keep in sync with run_comparison.sh)

RES_MAX="${RES_MAX:-10}"

THRUST_MAX="${THRUST_MAX:-25.0}"

LAT_MAX="${LAT_MAX:-6.0}"

DISABLE_LATERAL="${DISABLE_LATERAL:-0}"  # 0=false, 1=true

# Optional kernel scales (if you know d0/v0 from training printout)

KERNEL_D0="${KERNEL_D0:-}"

KERNEL_V0="${KERNEL_V0:-}"

KERNEL_D_CLIP="${KERNEL_D_CLIP:-6.0}"

KERNEL_V_CLIP="${KERNEL_V_CLIP:-6.0}"

mkdir -p "${OUT_DIR}" "${PLOT_DIR}"

echo "[INFO] Evaluating checkpoints:"

echo "  Physics:  ${CKPT_PHYS}"

echo "  MLP:      ${CKPT_MLP}"

echo "  KAN:      ${CKPT_KAN}"

echo "[INFO] Physics args (must match training): res_max=${RES_MAX} thrust_max=${THRUST_MAX} lat_max=${LAT_MAX} disable_lateral=${DISABLE_LATERAL}"

EXTRA_KERNEL_ARGS=()

if [[ -n "${KERNEL_D0}" && -n "${KERNEL_V0}" ]]; then

  echo "[INFO] Using kernel scales: d0=${KERNEL_D0} v0=${KERNEL_V0} d_clip=${KERNEL_D_CLIP} v_clip=${KERNEL_V_CLIP}"

  EXTRA_KERNEL_ARGS+=( --kernel_d0 "${KERNEL_D0}" --kernel_v0 "${KERNEL_V0}" --kernel_d_clip "${KERNEL_D_CLIP}" --kernel_v_clip "${KERNEL_V_CLIP}" )

else

  echo "[WARN] kernel_d0/kernel_v0 not provided. Eval will use model defaults."

  echo "       If training used auto_kernel_scales, you should pass the same d0/v0 here."

fi

DISABLE_LATERAL_FLAG=()

if [[ "${DISABLE_LATERAL}" == "1" ]]; then

  DISABLE_LATERAL_FLAG+=( --disable_lateral )

fi

python eval_uav_ctx.py \
  --ckpt_physics "${CKPT_PHYS}" \
  --ckpt_baseline_mlp "${CKPT_MLP}" \
  --ckpt_baseline_kan "${CKPT_KAN}" \
  --data_root "${DATA_ROOT}" \
  --batch_size 64 \
  --horizon_k 10 \
  --horizons "5,10,20,50" \
  --max_starts 2000 \
  --no_cache_z \
  --teacher_force_b3 \
  --out_dir "${OUT_DIR}" \
  --plot_dir "${PLOT_DIR}" \
  --res_max "${RES_MAX}" \
  --thrust_max "${THRUST_MAX}" \
  --lat_max "${LAT_MAX}" \
  "${DISABLE_LATERAL_FLAG[@]}" \
  "${EXTRA_KERNEL_ARGS[@]}"

