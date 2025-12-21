#!/usr/bin/env bash
set -e
MIXER=$1
OUT=$2
python -u /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/src/train.py \
  --data_root /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/data/boids \
  --out_dir ${OUT} \
  --mixer ${MIXER} \
  --vision_backbone smallcnn \
  --vision_dim 64 \
  --bs 16 --epochs 100 --lr 2e-4 --workers 4 --amp