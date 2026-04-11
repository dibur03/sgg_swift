#!/bin/bash
# Stage3 用：部署 Qwen3-VL-Embedding（ms-swift + vLLM 后端，OpenAI 兼容 /v1/embeddings）
# 流程参考同目录 vllm_setup.sh（多 GPU 多实例、nohup、curl 探活）。
#
# 说明：
# - 推荐使用 swift deploy：与 ms-swift 中 Qwen3-VL-Embedding 注册、模板、embedding 任务一致。
# - 若你坚持「纯 vLLM 官方 api_server」，见脚本末尾注释块（需本机 vLLM 版本支持该模型与 --task embed）。
#
# 环境变量（可选）：
#   MS_SWIFT_ROOT   ms-swift 根目录（默认：本脚本上溯四级）
#   MODEL_PATH      模型目录（默认：ModelScope 缓存下的 Qwen3-VL-Embedding-2B）
#   MODEL_NAME      served 名（默认与 MODEL 目录名一致时可改短名）
#   LOG_DIR         日志目录
#   PORT_BASE       首实例端口，第 i 张卡端口 = PORT_BASE + i（默认 9081）
#   NUM_GPUS        启动实例数（默认 4；按机器 GPU 数改）
#   ADAPTERS        可选 LoRA，例如：default=/path/to/checkpoint-2100（多个用空格，传给 swift 的 --adapters）

set -e
source ~/.bashrc 2>/dev/null || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MS_SWIFT_ROOT="${MS_SWIFT_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
MODEL_PATH="${MODEL_PATH:-/public/home/xiaojw2025/.cache/modelscope/hub/models/Qwen/Qwen3-VL-Embedding-2B}"
MODEL_NAME="${MODEL_NAME:-Qwen3-VL-Embedding-2B}"
LOG_DIR="${LOG_DIR:-${HOME}/vllm_logs/stage3_embedding}"
PORT_BASE="${PORT_BASE:-9081}"
NUM_GPUS="${NUM_GPUS:-4}"

echo "🔧 激活 conda（与 vllm_setup.sh 一致，可按需改环境名）..."
if [ -f "/public/home/xiaojw2025/anaconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck source=/dev/null
  source /public/home/xiaojw2025/anaconda3/etc/profile.d/conda.sh
  conda activate vllm || { echo "❌ 无法激活 conda 环境 vllm"; exit 1; }
fi

echo "🔍 GPU:"
nvidia-smi || true
echo "======================================="

mkdir -p "${LOG_DIR}"
cd "${MS_SWIFT_ROOT}"

echo ""
echo "================================================================================"
echo "🚀 Stage3 Embedding 服务（swift deploy + infer_backend=vllm）"
echo "================================================================================"
echo "📂 MS_SWIFT_ROOT: ${MS_SWIFT_ROOT}"
echo "📦 MODEL_PATH:    ${MODEL_PATH}"
echo "🏷️  MODEL_NAME:   ${MODEL_NAME}"
echo "📂 LOG_DIR:       ${LOG_DIR}"
echo "🔌 PORT_BASE:     ${PORT_BASE}（每卡 +0,+1,...）"
echo "🎮 NUM_GPUS:      ${NUM_GPUS}"
echo "================================================================================"

ADAPTER_ARGS=()
if [ -n "${ADAPTERS}" ]; then
  # 例：export ADAPTERS="default=/path/to/lora"
  ADAPTER_ARGS=(--adapters ${ADAPTERS})
  echo "🔌 LoRA: ${ADAPTERS}"
fi

for i in $(seq 0 $((NUM_GPUS - 1))); do
  GPU_ID=$i
  PORT=$((PORT_BASE + i))
  LOG_FILE="${LOG_DIR}/stage3_emb_swift_vllm_${i}.log"

  echo "🚀 实例 ${i}: GPU=${GPU_ID} PORT=${PORT} LOG=${LOG_FILE}"

  # swift deploy 会在端口占用时自动找空闲端口；单机多实例请显式错开 PORT_BASE。
  CUDA_VISIBLE_DEVICES=${GPU_ID} nohup swift deploy \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --model "${MODEL_PATH}" \
    --task_type embedding \
    --infer_backend vllm \
    --served_model_name "${MODEL_NAME}" \
    --vllm_gpu_memory_utilization 0.90 \
    --vllm_max_model_len 8192 \
    --vllm_enforce_eager true \
    "${ADAPTER_ARGS[@]}" \
    >"${LOG_FILE}" 2>&1 &

  echo "   PID: $!"
  sleep 2
done

echo "================================================================================"
echo "⏳ 等待服务初始化（约 40s）..."
sleep 40
echo "================================================================================"
echo "🔍 探活 /v1/models"
for i in $(seq 0 $((NUM_GPUS - 1))); do
  PORT=$((PORT_BASE + i))
  if curl -s "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "   ✅ 端口 ${PORT}: OK"
  else
    echo "   ⚠️  端口 ${PORT}: 无响应，见 ${LOG_DIR}/stage3_emb_swift_vllm_${i}.log"
  fi
done

echo ""
echo "客户端示例（与 predict_scene_graph_recall_stage3_api_thread.py 一致）："
echo "  export API_HOST=127.0.0.1"
echo "  export API_PORTS=${PORT_BASE},$((PORT_BASE+1)),$((PORT_BASE+2)),$((PORT_BASE+3))"
echo "  python predict_scene_graph_recall_stage3_api_thread.py --api_model ${MODEL_NAME} ..."
echo ""
echo "🔄 监控：wait（Ctrl+C 后请自行 pkill swift/vllm 相关进程）"
wait

# =============================================================================
# 备选：原生 vLLM OpenAI Server（未在全部版本验证 Qwen3-VL-Embedding，仅供参考）
# =============================================================================
# conda activate vllm
# CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
#   --model "${MODEL_PATH}" \
#   --served-model-name "${MODEL_NAME}" \
#   --task embed \
#   --port 9081 \
#   --gpu-memory-utilization 0.90 \
#   --max-model-len 8192 \
#   --enforce-eager \
#   --trust-remote-code
