#!/bin/bash
#SBATCH --job-name=vllm_server
#SBATCH -A hexm-critical
#SBATCH --partition=critical
#SBATCH --output=/public/home/xiaojw2025/Workspace/vllm/slurm/infer_%j.out
#SBATCH --error=/public/home/xiaojw2025/Workspace/vllm/slurm/infer_%j.err
#SBATCH --time=15:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --gres=gpu:NVIDIAA40:2
#SBATCH --mail-type=all
#SBATCH --mail-user=mxzxx093834@163.com



set -e
source ~/.bashrc 

# 记录启动时间
START_TIME=$(date +%s)
START_TIME_STR=$(date "+%Y-%m-%d %H:%M:%S")
# export CUDA_VISIBLE_DEVICES=0,1,2,3  # 旧方案：所有GPU可见，使用tensor-parallel

# 激活conda环境
echo "🔧 激活conda环境..."
source /public/home/xiaojw2025/anaconda3/etc/profile.d/conda.sh
conda activate vllm || { echo "❌ 无法激活环境"; exit 1; }

# 检查GPU状态
echo "🔍 检查GPU状态..."
nvidia-smi
echo "======================================="



echo ""
echo "================================================================================"
echo "🚀 开始启动 vLLM 多实例服务（4个独立实例）"
echo "================================================================================"
echo "🐍 Python版本: $(python --version 2>&1)"
echo "🔧 Conda环境: $CONDA_DEFAULT_ENV"
echo "⏰ 启动时间: $(date "+%Y-%m-%d %H:%M:%S")"
echo "================================================================================"
echo ""

# ==============================
# 旧方案（单实例，tensor-parallel）- 已注释
# ==============================
# python -m vllm.entrypoints.openai.api_server \
#     --model /public/home/xiaojw2025/Workspace/VLM2Vec/models/Qwen3-VL-4B-Instruct \
#     --served-model-name Qwen3-VL-4B-Instruct \
#     --tensor-parallel-size 4 \
#     --gpu-memory-utilization 0.95 \
#     --max-model-len 8192 \
#     --max-num-seqs 256 \
#     --dtype auto \
#     --enforce-eager \
#     --trust-remote-code \
#     --port 8890

# ==============================
# 新方案：4个独立实例（每张GPU一个）
# 目标：吞吐量 x4
# ==============================

MODEL_PATH="/inspurfs/group/hexm/ov_sgg/models/sft/vlm_sft_qwen3_4b/qwen3-vl-4b-fsdp-fsdp2-sp1-fsdp-20260204/global_step_152/huggingface"
MODEL_NAME="Qwen3-VL-4B-Instruct"
LOG_DIR="/public/home/xiaojw2025/Workspace/vllm/slurm"

echo "📦 模型路径: $MODEL_PATH"
echo "📂 日志目录: $LOG_DIR"
echo ""

# 启动 4 个独立的 vLLM 实例
for i in {0..2}; do
    GPU_ID=$i
    PORT=$((8891 + i))
    LOG_FILE="${LOG_DIR}/sft_vllm_instance_${i}.log"
    
    echo "🚀 启动实例 $i："
    echo "   - GPU: $GPU_ID"
    echo "   - 端口: $PORT"
    echo "   - 日志: $LOG_FILE"
    
    CUDA_VISIBLE_DEVICES=$GPU_ID nohup python -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_PATH" \
        --served-model-name "$MODEL_NAME" \
        --port $PORT \
        --gpu-memory-utilization 0.95 \
        --max-model-len 8192 \
        --max-num-seqs 256 \
        --dtype auto \
        --enforce-eager \
        --trust-remote-code \
        > "$LOG_FILE" 2>&1 &
    
    # 记录进程ID
    INSTANCE_PID=$!
    echo "   - PID: $INSTANCE_PID"
    echo ""
    
    # 稍微延迟，避免同时启动导致资源竞争
    sleep 2
done

echo "================================================================================"
echo "✅ 所有实例启动命令已执行"
echo "================================================================================"
echo "⏰ 当前时间: $(date "+%Y-%m-%d %H:%M:%S")"
echo "📝 等待实例初始化（约30秒）..."
echo "================================================================================"
echo ""

# 等待实例启动并初始化
sleep 30

echo "================================================================================"
echo "🔍 检查实例状态"
echo "================================================================================"

# 检查各实例是否正常运行
for i in {0..2}; do
    PORT=$((8891 + i))
    LOG_FILE="${LOG_DIR}/vllm_instance_${i}.log"
    
    echo "实例 $i (端口 $PORT):"
    if curl -s http://localhost:$PORT/v1 > /dev/null 2>&1; then
        echo "   ✅ 运行正常"
    else
        echo "   ⚠️  无法连接，请检查日志: $LOG_FILE"
    fi
done



# 保持脚本运行，监控服务状态
echo "🔄 服务监控中... (按 Ctrl+C 停止所有实例)"
echo ""

# 等待任意后台进程结束
wait


# 记录结束时间和耗时
END_TIME=$(date +%s)
END_TIME_STR=$(date "+%Y-%m-%d %H:%M:%S")
ELAPSED_TIME=$((END_TIME - START_TIME))
ELAPSED_HOURS=$((ELAPSED_TIME / 3600))
ELAPSED_MINS=$(((ELAPSED_TIME % 3600) / 60))
ELAPSED_SECS=$((ELAPSED_TIME % 60))

echo ""
echo "================================================================================"
echo "✅ 推理任务完成"
echo "================================================================================"
echo "⏰ 开始时间: $START_TIME_STR"
echo "⏰ 结束时间: $END_TIME_STR"
echo "⏱️  总耗时: ${ELAPSED_HOURS}小时 ${ELAPSED_MINS}分钟 ${ELAPSED_SECS}秒 (${ELAPSED_TIME}秒)"
echo "📝 Job ID: $SLURM_JOB_ID"
echo "================================================================================"