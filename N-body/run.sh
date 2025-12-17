#!/bin/bash

# 使用方法：
# 1. 给权限: chmod +x run_script.sh
# 2. 运行单个模型: ./run_script.sh kan
# 3. 运行所有模型: ./run_script.sh all

MODE='ours_mlp'
EPOCHS=150
SAVE_DIR="experiment_results"

echo "==========================================="
echo "   Physics World Model Training Script     "
echo "==========================================="

run_training() {
    MODEL_TYPE=$1
    echo ">> Starting training for: $MODEL_TYPE"
    python train.py \
        --model_type $MODEL_TYPE \
        --epochs $EPOCHS \
        --save_dir $SAVE_DIR
    echo ">> Finished $MODEL_TYPE"
    echo "-------------------------------------------"
}

if [ "$MODE" == "mlp" ]; then
    run_training "baseline_mlp"

elif [ "$MODE" == "ours_mlp" ]; then
    run_training "ours_mlp"

elif [ "$MODE" == "kan" ]; then
    run_training "ours_kan"

elif [ "$MODE" == "all" ]; then
    echo "🚀 Running ALL experiments sequentially..."
    run_training "baseline_mlp"
    run_training "ours_mlp"
    run_training "ours_kan"
    # 如果运行了所有实验，自动调用画图脚本
    if [ -f "plot_results.py" ]; then
        echo "📊 Generating Comparison Plot..."
        python plot_results.py --result_dir $SAVE_DIR
    fi

else
    echo "Error: Invalid mode."
    echo "Usage: ./run_script.sh [mlp | ours_mlp | kan | all]"
fi