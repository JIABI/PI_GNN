#!/usr/bin/env bash
set -e

#bash /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/gen_data.sh
#python -m make_dataset_seq --out_dir /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/data/boids_seq --train_eps 2000 --val_eps 200 --test_eps 200 --T 200 --N 16 --H 48 --W 48


bash /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/train.sh physick /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/boids_physick
bash /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/train.sh mlp     /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/boids_mlp
bash /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/train.sh kan     /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/boids_kan

bash /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/eval.sh physick /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/boids_physick/best.pth out/eval_physick
#bash /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/eval.sh mlp     out/boids_mlp/best.pth     out/eval_mlp
#bash /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/eval.sh kan     out/boids_kan/best.pth     out/eval_kan

#python -m eval_rollout   --data_root /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/data/boids_seq --split test   --ckpt /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/boids_physick/best.pth   --out_dir /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/eval_physick_rollout   --mixer physick --window 51 --stride 5 --amp


python -m eval_rollout --data_root /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/data/boids_seq --split test \
  --ckpt /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/boids_physick/best.pth --out_dir /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/eval_physick_rollout_101 \
  --mixer physick --window 101 --stride 5 --bs 16 --workers 4 --amp

python -m eval_rollout --data_root /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/data/boids_seq --split test \
  --ckpt /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/boids_mlp/best.pth --out_dir /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/eval_mlp_rollout_101 \
  --mixer mlp --window 101 --stride 5 --bs 16 --workers 4 --amp

python -m eval_rollout --data_root /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/data/boids_seq --split test \
  --ckpt /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/boids_kan/best.pth --out_dir /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/eval_kan_rollout_101 \
  --mixer kan --window 101 --stride 5 --bs 16 --workers 4 --amp

python -u scripts/plot.py \
  --physick /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/eval_physick_rollout_101/eval_summary.json \
  --mlp     /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/eval_mlp_rollout_101/eval_summary.json \
  --kan     /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/eval_kan_rollout_101/eval_summary.json \
  --out     /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/plots/boids_rollout_posmse_101.png


python scripts/plot_rollout.py \
  --physick /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/eval_physick_rollout_101/rollout_vel_mse.npy \
  --mlp /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/eval_mlp_rollout_101/rollout_vel_mse.npy \
  --kan /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/eval_kan_rollout_101/rollout_vel_mse.npy \
  --out  /home/ubuntu/PycharmProjects/PI_GNN/boids_worldmodel/scripts/out/plots/boids_rollout_velmse_101.png

