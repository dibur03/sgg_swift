#!/bin/bash
#SBATCH --job-name=stage3
#SBATCH -A hexm-critical
#SBATCH --partition=critical
#SBATCH --output=/public/home/xiaojw2025/Workspace/RAHP/slurm/logs/stage3_%j.out
#SBATCH --error=/public/home/xiaojw2025/Workspace/RAHP/slurm/logs/stage3_%j.err
#SBATCH --time=100:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1

#SBATCH --exclude=ai_gpu28,ai_gpu29
#SBATCH --cpus-per-task=24
#SBATCH --mem=300G
#SBATCH --gres=gpu:4
#SBATCH --mail-type=all
#SBATCH --mail-user=mxzxx093834@163.com

# 第三阶段：使用Stage2生成的加权描述进行embedding相似度匹配
# 实验组4：加权Stage2描述（Top-K，包含相似度分数和谓词名称）


set -e
source ~/.bashrc 

# 记录启动时间
START_TIME=$(date +%s)
START_TIME_STR=$(date "+%Y-%m-%d %H:%M:%S")

echo "================================================================================"
echo "🚀 Stage3 Embedding相似度匹配任务启动"
echo "================================================================================"
echo "📅 启动时间: $START_TIME_STR"
echo "📝 Job ID: $SLURM_JOB_ID"
echo "💻 Node: $SLURM_NODELIST"
echo "🎯 GPU数量: $SLURM_GPUS_ON_NODE"
echo "⚙️  任务数: $SLURM_NTASKS"
echo "📂 工作目录: $(pwd)"
echo "👤 用户: $(whoami)"
echo "================================================================================"

# 激活conda环境
echo "🔧 激活conda环境..."
source /public/home/xiaojw2025/anaconda3/etc/profile.d/conda.sh
conda activate qwen || { echo "❌ 无法激活环境"; exit 1; }

# 设置CUDA环境变量（SLURM会自动设置CUDA_VISIBLE_DEVICES，确保使用它）
# 如果SLURM没有设置，尝试从SLURM环境变量中获取
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    if [ -n "$SLURM_STEP_GPUS" ]; then
        export CUDA_VISIBLE_DEVICES=$SLURM_STEP_GPUS
    elif [ -n "$SLURM_JOB_GPUS" ]; then
        export CUDA_VISIBLE_DEVICES=$SLURM_JOB_GPUS
    fi
fi
echo "🔧 CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-未设置（将使用所有可见GPU）}"
echo "🔧 SLURM_GPUS_ON_NODE: ${SLURM_GPUS_ON_NODE:-未设置}"

# 检查GPU状态
echo "🔍 检查GPU状态..."
nvidia-smi
echo "======================================="
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# 配置Flash Attention环境变量（如果GPU支持）
echo "🔧 配置Flash Attention..."
export FLASH_ATTENTION_DISABLE=0
export USE_FLASH_ATTENTION=1
export FLASH_ATTENTION_FORCE_BUILD=0
export FLASH_ATTENTION_SKIP_CUDA_BUILD=0
echo "   Flash Attention环境变量已设置"

# 切换到工作目录
cd /public/home/xiaojw2025/ms-swift || { echo "❌ 无法切换到工作目录"; exit 1; }

# 执行推理（自动检测GPU数量）
PYTHON_SCRIPT="/public/home/xiaojw2025/ms-swift/examples/infer/ov_sgg/predict_scene_graph_recall_stage3.py"

# 检测可用的GPU数量
# 优先使用SLURM环境变量，如果没有则使用PyTorch检测
if [ -n "$SLURM_GPUS_ON_NODE" ]; then
    NUM_GPUS=$SLURM_GPUS_ON_NODE
elif [ -n "$SLURM_JOB_GPUS" ]; then
    NUM_GPUS=$(echo $SLURM_JOB_GPUS | tr ',' '\n' | wc -l)
else
    # 使用Python检测GPU数量
    NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)" 2>/dev/null || echo "0")
fi

echo ""
echo "================================================================================"
echo "🚀 开始执行Stage3推理"
echo "================================================================================"
echo "📜 执行脚本: $PYTHON_SCRIPT"
echo "🎯 GPU数量: ${NUM_GPUS} (自动检测)"
echo "🐍 Python版本: $(python --version 2>&1)"
echo "🔧 Conda环境: $CONDA_DEFAULT_ENV"
echo "📂 工作目录: $(pwd)"
echo "⏰ 执行开始时间: $(date "+%Y-%m-%d %H:%M:%S")"
echo "================================================================================"
echo ""

# 在Python脚本执行前，验证CUDA是否可用
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'CUDA版本: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}'); print(f'GPU数量: {torch.cuda.device_count() if torch.cuda.is_available() else 0}')" || echo "⚠️  PyTorch CUDA检查失败"

# 如果检测到GPU数量大于0，则使用检测到的数量；否则让Python脚本自动使用所有GPU
if [ "$NUM_GPUS" -gt 0 ]; then
    python $PYTHON_SCRIPT --num_gpus $NUM_GPUS
else
    echo "⚠️  警告: 无法检测GPU数量，将使用Python脚本的默认设置（使用所有可用GPU）"
    python $PYTHON_SCRIPT
fi

# 记录结束时间和耗时
END_TIME=$(date +%s)
END_TIME_STR=$(date "+%Y-%m-%d %H:%M:%S")
ELAPSED_TIME=$((END_TIME - START_TIME))
ELAPSED_HOURS=$((ELAPSED_TIME / 3600))
ELAPSED_MINS=$(((ELAPSED_TIME % 3600) / 60))
ELAPSED_SECS=$((ELAPSED_TIME % 60))

echo ""
echo "================================================================================"
echo "✅ Stage3推理任务完成"
echo "================================================================================"
echo "⏰ 开始时间: $START_TIME_STR"
echo "⏰ 结束时间: $END_TIME_STR"
echo "⏱️  总耗时: ${ELAPSED_HOURS}小时 ${ELAPSED_MINS}分钟 ${ELAPSED_SECS}秒 "
echo "📝 Job ID: $SLURM_JOB_ID"
echo "================================================================================"