#!/bin/bash
#SBATCH --job-name=vllm_server
#SBATCH -A hexm-critical
#SBATCH --partition=critical
#SBATCH --output=/public/home/xiaojw2025/Workspace/vllm/slurm/infer_%j.out
#SBATCH --error=/public/home/xiaojw2025/Workspace/vllm/slurm/infer_%j.err
#SBATCH --time=100:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1

#SBATCH --exclude=ai_gpu28,ai_gpu29,ai_gpu16
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --gres=gpu:2
#SBATCH --mail-type=all
#SBATCH --mail-user=mxzxx093834@163.com

# 基于Qwen2-VL-2B-Instruct模型


set -e
source ~/.bashrc 
cd /public/home/xiaojw2025/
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
#     --model /public/home/xiaojw2025/.cache/modelscope/hub/models/Qwen/Qwen3-VL-8B-Instruct \
#     --served-model-name Qwen3-VL-8B-Instruct \
#     --tensor-parallel-size 2 \
#     --gpu-memory-utilization 0.9 \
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

# MODEL_PATH="/public/home/xiaojw2025/.cache/modelscope/hub/models/Qwen/Qwen3-VL-8B-Instruct"
# MODEL_NAME="Qwen3-VL-8B-Instruct"
# LOG_DIR="/public/home/xiaojw2025/Workspace/vllm/slurm"
MODEL_PATH="/public/home/xiaojw2025/.cache/modelscope/hub/models/Qwen/Qwen3-VL-8B-Instruct"
MODEL_NAME="Qwen3-VL-8B-Instruct"
LOG_DIR="/public/home/xiaojw2025/Workspace/vllm/slurm"

# GPU内存利用率（可根据模型大小和GPU内存调整）
# 对于大模型（如30B），建议降低到0.7-0.8
# 对于小模型（如8B），可以使用0.9-0.95
# 可通过环境变量 GPU_MEMORY_UTILIZATION 覆盖默认值
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"  # 默认0.75

echo "📦 模型路径: $MODEL_PATH"
echo "📂 日志目录: $LOG_DIR"
echo "💾 GPU内存利用率: $GPU_MEMORY_UTILIZATION (可通过环境变量 GPU_MEMORY_UTILIZATION 调整)"
echo ""

# ==============================
# 设置兼容性环境变量（适用于计算能力 < 8.0 的 GPU，如 TITAN RTX）
# ==============================
echo "🔧 设置兼容性环境变量（适用于计算能力 < 8.0 的 GPU）..."
export TRITON_INTERPRET=1  # 使用 Triton 解释模式，避免编译不兼容的 kernel
export VLLM_USE_TRITON_FLASH_ATTN=0  # 禁用 Triton Flash Attention
export VLLM_USE_V1=0  # 强制使用 v0 engine，避免 encoder cache 初始化卡死
export CUDA_LAUNCH_BLOCKING=0  # 异步 CUDA 执行
export PYTHONUNBUFFERED=1  # 确保输出实时显示
# 设置内存分配器，避免 free(): invalid pointer 错误（使用新的环境变量名）
export PYTORCH_ALLOC_CONF=max_split_size_mb:512
echo "   ✓ TRITON_INTERPRET=1 (使用解释模式)"
echo "   ✓ VLLM_USE_TRITON_FLASH_ATTN=0 (禁用 Triton Flash Attention)"
echo "   ℹ️  VLLM_USE_V1=0 (强制使用 v0 engine，避免 encoder cache 初始化卡死)"
echo "   ✓ PYTORCH_ALLOC_CONF=max_split_size_mb:512 (优化内存分配)"
echo ""

# 检查GPU内存使用情况
echo "🔍 检查GPU内存状态..."
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader,nounits | while IFS=',' read -r idx name total used free; do
    idx=$(echo $idx | xargs)
    name=$(echo $name | xargs)
    total=$(echo $total | xargs)
    used=$(echo $used | xargs)
    free=$(echo $free | xargs)
    used_pct=$((used * 100 / total))
    free_pct=$((free * 100 / total))
    echo "   GPU $idx ($name): 已用 ${used}MB/${total}MB (${used_pct}%), 可用 ${free}MB (${free_pct}%)"
done
echo ""

# 启动 4 个独立的 vLLM 实例
for i in {0..1}; do
    GPU_ID=$i
    PORT=$((8891 + i))
    LOG_FILE="${LOG_DIR}/${SLURM_JOB_ID}_vllm_instance_${i}.log"
    
    echo "🚀 启动实例 $i："
    echo "   - GPU: $GPU_ID"
    echo "   - 端口: $PORT"
    echo "   - 日志: $LOG_FILE"
    
    # 检查GPU可用内存
    GPU_FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU_ID 2>/dev/null | xargs)
    GPU_TOTAL_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i $GPU_ID 2>/dev/null | xargs)
    if [ -n "$GPU_FREE_MB" ] && [ -n "$GPU_TOTAL_MB" ]; then
        # 计算GB（如果bc不可用，使用awk）
        if command -v bc >/dev/null 2>&1; then
            GPU_FREE_GB=$(echo "scale=2; $GPU_FREE_MB / 1024" | bc)
            GPU_TOTAL_GB=$(echo "scale=2; $GPU_TOTAL_MB / 1024" | bc)
        else
            GPU_FREE_GB=$(awk "BEGIN {printf \"%.2f\", $GPU_FREE_MB / 1024}")
            GPU_TOTAL_GB=$(awk "BEGIN {printf \"%.2f\", $GPU_TOTAL_MB / 1024}")
        fi
        # 计算需要的内存
        NEEDED_MB=$(awk "BEGIN {printf \"%.0f\", $GPU_TOTAL_MB * $GPU_MEMORY_UTILIZATION}")
        NEEDED_GB=$(awk "BEGIN {printf \"%.2f\", $NEEDED_MB / 1024}")
        
        echo "   - GPU内存: ${GPU_FREE_GB}GB 可用 / ${GPU_TOTAL_GB}GB 总计"
        echo "   - 内存利用率: ${GPU_MEMORY_UTILIZATION} (需要约 ${NEEDED_GB}GB)"
        
        # 警告：如果可用内存不足
        if [ "$GPU_FREE_MB" -lt "$NEEDED_MB" ]; then
            echo "   ⚠️  警告: GPU可用内存 (${GPU_FREE_GB}GB) 小于所需内存 (${NEEDED_GB}GB)"
            echo "   建议: 降低 GPU_MEMORY_UTILIZATION 或清理其他占用GPU的进程"
        fi
    else
        echo "   - GPU内存: 无法查询"
    fi
    
    CUDA_VISIBLE_DEVICES=$GPU_ID nohup python -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_PATH" \
        --served-model-name "$MODEL_NAME" \
        --port $PORT \
        --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \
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

# 等待实例启动并初始化（增加等待时间，因为模型加载和encoder cache初始化需要时间）
# 对于8B模型，通常需要60-90秒；对于30B模型，可能需要2-3分钟
echo "📝 等待实例初始化（约120秒，模型加载和encoder cache初始化中...）"
echo "   提示: 模型加载通常需要30-60秒，encoder cache初始化需要额外30-60秒"
sleep 120

echo "================================================================================"
echo "🔍 检查实例状态"
echo "================================================================================"

# 检查各实例是否正常运行
API_HOST=$(hostname)  # 自动获取当前节点主机名
API_PORTS=()  # 存储所有可用端口
AVAILABLE_PORTS=()  # 存储已验证可用的端口

# 检查服务是否真的启动成功（最多重试10次，每次等待15秒）
# 因为encoder cache初始化可能需要较长时间
MAX_RETRIES=10
RETRY_INTERVAL=15

for i in {0..1}; do
    PORT=$((8891 + i))
    LOG_FILE="${LOG_DIR}/${SLURM_JOB_ID}_vllm_instance_${i}.log"
    
    echo "实例 $i (端口 $PORT):"
    
    # 先检查日志文件，看是否有错误或初始化完成标志
    if [ -f "$LOG_FILE" ]; then
        # 检查是否有严重错误
        if grep -q "free(): invalid pointer" "$LOG_FILE" || grep -q "Segmentation fault" "$LOG_FILE" || grep -q "Aborted" "$LOG_FILE" || grep -q "Engine core initialization failed" "$LOG_FILE"; then
            echo "   ❌ 服务启动失败，检测到严重错误"
            echo "   请查看日志: $LOG_FILE"
            tail -20 "$LOG_FILE"
            continue
        fi
        
        # 检查是否已经完成初始化（服务就绪的标志）
        if grep -q "Uvicorn running on" "$LOG_FILE" || grep -q "Application startup complete" "$LOG_FILE" || grep -q "Started server process" "$LOG_FILE"; then
            echo "   ℹ️  检测到服务已启动（日志中有启动标志）"
        fi
    fi
    
    # 尝试连接服务（重试机制）
    SERVICE_READY=false
    for retry in $(seq 1 $MAX_RETRIES); do
        # 检查服务是否响应
        if curl -s --max-time 5 http://localhost:$PORT/v1/models > /dev/null 2>&1; then
            echo "   ✅ 运行正常 (重试 $retry/$MAX_RETRIES)"
            API_PORTS+=($PORT)
            AVAILABLE_PORTS+=($PORT)
            SERVICE_READY=true
            break
        else
            if [ $retry -lt $MAX_RETRIES ]; then
                # 显示日志的最后几行，帮助诊断初始化进度
                if [ -f "$LOG_FILE" ]; then
                    LAST_LINE=$(tail -1 "$LOG_FILE" 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-80)
                    if [ -n "$LAST_LINE" ]; then
                        echo "   ⏳ 等待服务就绪... (重试 $retry/$MAX_RETRIES) - 最后日志: ${LAST_LINE}..."
                    else
                        echo "   ⏳ 等待服务就绪... (重试 $retry/$MAX_RETRIES)"
                    fi
                else
                    echo "   ⏳ 等待服务就绪... (重试 $retry/$MAX_RETRIES)"
                fi
                sleep $RETRY_INTERVAL
            fi
        fi
    done
    
    if [ "$SERVICE_READY" = false ]; then
        echo "   ⚠️  无法连接，请检查日志: $LOG_FILE"
        echo "   最后几行日志:"
        tail -10 "$LOG_FILE" 2>/dev/null || echo "   无法读取日志文件"
        API_PORTS+=($PORT)  # 仍然添加到列表，但标记为可能不可用
    fi
done

echo ""
echo "================================================================================"
echo "📋 API 配置信息"
echo "================================================================================"
echo "API 主机: $API_HOST"
echo "API 端口: ${API_PORTS[@]}"
echo "可用端口: ${AVAILABLE_PORTS[@]}"
echo "================================================================================"
echo ""

# 检查是否有可用的服务
if [ ${#AVAILABLE_PORTS[@]} -eq 0 ]; then
    echo "================================================================================"
    echo "❌ 错误: 没有可用的 vLLM 服务实例"
    echo "================================================================================"
    echo "所有服务实例启动失败，无法继续推理任务。"
    echo "请检查日志文件以了解失败原因："
    for i in {0..1}; do
        LOG_FILE="${LOG_DIR}/${SLURM_JOB_ID}_vllm_instance_${i}.log"
        if [ -f "$LOG_FILE" ]; then
            echo "  - 实例 $i: $LOG_FILE"
        fi
    done
    echo ""
    echo "🔄 继续监控服务状态（等待手动检查）..."
    echo "按 Ctrl+C 停止"
    wait
    exit 1
fi

# ==============================
# 自动调用推理脚本
# ==============================
SCRIPT_DIR="/public/home/xiaojw2025/ms-swift/examples/infer/ov_sgg"
INFERENCE_SCRIPT="${SCRIPT_DIR}/generate_relation_stage2_api_thread.py"

# 检查推理脚本是否存在
if [ ! -f "$INFERENCE_SCRIPT" ]; then
    echo "⚠️  推理脚本不存在: $INFERENCE_SCRIPT"
    echo "🔄 继续监控服务状态..."
else
    echo "================================================================================"
    echo "🚀 开始自动调用推理脚本"
    echo "================================================================================"
    
    # 将端口列表转换为逗号分隔的字符串，用于环境变量
    PORTS_STR=$(IFS=','; echo "${API_PORTS[*]}")
    
    # 设置环境变量，供 Python 脚本自动读取（API 配置自动检测）
    export VLLM_API_HOST="$API_HOST"
    export VLLM_API_PORTS="$PORTS_STR"
    export VLLM_API_MODEL="$MODEL_NAME"
    
    # 可以通过环境变量自定义以下配置（如果未设置，使用默认值）
    # 注意：也可以通过命令行参数覆盖这些值
    STAGE1_RESULT="${STAGE1_RESULT:-/public/home/xiaojw2025/Data/embedding_similarity/vlm2vec_qwen2vl/result_recall_2000_filter_01/result_recall_2000_filter_01.json}"
    INPUT_DATA="${INPUT_DATA:-/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json}"
    OUTPUT_FILE="${OUTPUT_FILE:-/public/home/xiaojw2025/Data/stage2/qwen3_vl_8b/2000_01_vlm2vec.json}"
    MAX_WORKERS="${MAX_WORKERS:-64}"
    MAX_TOKENS="${MAX_TOKENS:-2048}"
    TEMPERATURE="${TEMPERATURE:-0.7}"
    TIMEOUT="${TIMEOUT:-120}"
    MAX_RETRIES="${MAX_RETRIES:-3}"
    ALL_PAIRS_FLAG="${ALL_PAIRS:-false}"
    
    echo "📝 推理配置:"
    echo "   - Stage1结果: $STAGE1_RESULT"
    echo "   - 输入数据: $INPUT_DATA"
    echo "   - 输出文件: $OUTPUT_FILE"
    echo "   - API主机: $API_HOST (自动检测)"
    echo "   - API端口: $PORTS_STR (自动检测)"
    echo "   - API模型: $MODEL_NAME (自动检测)"
    echo "   - 最大线程数: $MAX_WORKERS"
    echo "   - Max Tokens: $MAX_TOKENS"
    echo "   - Temperature: $TEMPERATURE"
    echo "   - Timeout: $TIMEOUT"
    echo "   - Max Retries: $MAX_RETRIES"
    echo "   - 推理全部pair: $ALL_PAIRS_FLAG"
    echo ""
    echo "💡 提示: 可以通过设置环境变量来自定义配置，例如:"
    echo "   export STAGE1_RESULT=/path/to/stage1.json"
    echo "   export INPUT_DATA=/path/to/input.json"
    echo "   export OUTPUT_FILE=/path/to/output.json"
    echo "   export MAX_WORKERS=128"
    echo "   export ALL_PAIRS=true"
    echo ""
    
    # 构建 Python 脚本调用命令
    # API 配置通过环境变量自动传递，其他配置通过命令行参数传递
    PYTHON_CMD="python $INFERENCE_SCRIPT"
    PYTHON_CMD="$PYTHON_CMD --stage1_result \"$STAGE1_RESULT\""
    PYTHON_CMD="$PYTHON_CMD --input_data \"$INPUT_DATA\""
    PYTHON_CMD="$PYTHON_CMD --output \"$OUTPUT_FILE\""
    PYTHON_CMD="$PYTHON_CMD --max_workers $MAX_WORKERS"
    PYTHON_CMD="$PYTHON_CMD --max_tokens $MAX_TOKENS"
    PYTHON_CMD="$PYTHON_CMD --temperature $TEMPERATURE"
    PYTHON_CMD="$PYTHON_CMD --timeout $TIMEOUT"
    PYTHON_CMD="$PYTHON_CMD --max_retries $MAX_RETRIES"
    
    if [ "$ALL_PAIRS_FLAG" = "true" ]; then
        PYTHON_CMD="$PYTHON_CMD --all_pairs"
    fi
    
    echo "🔧 执行推理脚本..."
    echo "命令: $PYTHON_CMD"
    echo "环境变量 (API配置):"
    echo "   VLLM_API_HOST=$VLLM_API_HOST"
    echo "   VLLM_API_PORTS=$VLLM_API_PORTS"
    echo "   VLLM_API_MODEL=$VLLM_API_MODEL"
    echo ""
    
    # 执行推理脚本（前台运行，完成后继续监控服务）
    eval $PYTHON_CMD
    
    INFERENCE_EXIT_CODE=$?
    
    if [ $INFERENCE_EXIT_CODE -eq 0 ]; then
        echo ""
        echo "================================================================================"
        echo "✅ 推理任务完成"
        echo "================================================================================"
    else
        echo ""
        echo "================================================================================"
        echo "⚠️  推理任务异常退出 (退出码: $INFERENCE_EXIT_CODE)"
        echo "================================================================================"
    fi
fi

# 保持脚本运行，监控服务状态
echo ""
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