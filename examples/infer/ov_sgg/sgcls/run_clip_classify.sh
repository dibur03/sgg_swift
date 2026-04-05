#!/bin/bash
# ============================================================
# CLIP 物体分类 + RAHP 对齐评估 一键运行脚本
#
# 用法:
#   bash run_clip_classify.sh [conda_env_name]
#
# 默认使用 qwen 环境，也可指定其他环境:
#   bash run_clip_classify.sh pytorch
# ============================================================

set -e

CONDA_ENV="${1:-qwen}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUTPUT_DIR="/public/home/xiaojw2025/Data/sgcls_results"

echo "============================================================"
echo "  Step 0: 激活环境 & 安装依赖"
echo "============================================================"

# 激活 conda
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
echo "  已激活: $CONDA_ENV"
echo "  Python: $(which python)"
echo "  Torch:  $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'NOT FOUND')"

# 安装 open_clip (如果没有)
python -c "import open_clip" 2>/dev/null || {
    echo "  安装 open_clip_torch ..."
    pip install open_clip_torch -q
}
echo "  open_clip: $(python -c 'import open_clip; print(open_clip.__version__)')"

echo ""
echo "============================================================"
echo "  Step 1: CLIP 物体分类推理"
echo "============================================================"
echo ""

# 可选模型 (按精度从高到低):
#   EVA02-L-14-336  - 最高精度，较慢
#   ViT-H-14        - 很高精度
#   ViT-L-14-336    - 高精度，推荐
#   ViT-L-14        - 默认，平衡
#   ViT-B-16        - 较快
MODEL_NAME="${CLIP_MODEL:-ViT-L-14}"
OUTPUT_FILE="${OUTPUT_DIR}/stage0_clip_${MODEL_NAME}_results.json"

python "${SCRIPT_DIR}/clip_object_classifier.py" \
    --model_name "$MODEL_NAME" \
    --batch_size 64 \
    --box_expand 0.15 \
    --templates ensemble \
    --output_file "$OUTPUT_FILE"

echo ""
echo "============================================================"
echo "  Step 2: RAHP 对齐版 SGCLS 评估"
echo "============================================================"
echo ""

python "${SCRIPT_DIR}/sgcls_evaluator_rahp.py" \
    --obj_file "$OUTPUT_FILE"

echo ""
echo "============================================================"
echo "  全部完成!"
echo ""
echo "  分类结果: $OUTPUT_FILE"
echo "  评估结果: ${OUTPUT_DIR}/evaluation_results_rahp.json"
echo ""
echo "  如需更换模型，设置环境变量:"
echo "    CLIP_MODEL=ViT-H-14 bash run_clip_classify.sh"
echo "    CLIP_MODEL=EVA02-L-14-336 bash run_clip_classify.sh"
echo "============================================================"
