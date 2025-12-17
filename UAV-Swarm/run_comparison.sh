python train_baseline.py --model baseline_mlp --epochs 20 --batch_size 32 --horizon_k 10
python train_baseline.py --model basic_kan    --epochs 20 --batch_size 32 --horizon_k 10
python train.py --epochs 20 --batch_size 32 --horizon_k 10 --save_name physics_kan_v51.pt

python eval_uav_ctx.py \
  --ckpt_physics checkpoints/physics_kan_v51.pt \
  --ckpt_baseline checkpoints/baseline_mlp_ctx.pt \
  --baseline_kind baseline_mlp \
  --horizon_k 10 \
  --horizons 5,10,20,50 \
  --max_starts 2000 \
  --cache_z \
  --out_dir eval_outputs_v51




