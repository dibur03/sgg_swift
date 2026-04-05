#!/usr/bin/env bash
# Qwen3-VL-Embedding 文本–文本（InfoNCE）LoRA 微调：纯文本、不喂图像（与 --strict-text 一致）。
#
# 数据流（默认路径可按环境变量覆盖）:
#   1) OpenRLHF datamaker 产出扁平 JSONL: query + positive (+ 可选 image 字段，训练不使用)
#   2) 本脚本自动转为 ms-swift InfoNCE JSONL（messages / positive_messages）
#   3) validate_embedding_infonce_jsonl.py --strict-text 校验无 <image> 等媒体占位
#
# 与 Stage3 推理对齐:
#   query 应与 eval 时送入 embedder 的 CoT 同分布；positive 为「The subject is <p> the object.」类探针句。
#
# 负样本（默认开启 PREDICATE_FULL_NEG=1）:
#   每个样本的负例为 VG150 中除 GT 谓词外其余 49 个谓词的标准探针句（需扁平 JSONL 含 predicate，
#   或与 positive 同句式以便解析）。训练时务必 export INFONCE_HARD_NEGATIVES=49 与 INFONCE_USE_BATCH=False
#   （本脚本已默认导出），否则损失仍会混入 batch 内其它样本当负例或截断负例数。
#   每步前向条数 ≈ batch_size×(1 + P条正例模板 + 49)；P 随谓词变化（见 predicate_probe_templates.json）。
#   显存吃紧请减小 TRAIN_BS，或 export PREDICATE_TEMPLATES_JSON= 跳过多正例仅保留扁平 positive，
#   或关 PREDICATE_FULL_NEG 退回旧数据流。
#
# 多正样本（默认）：PREDICATE_TEMPLATES_JSON 指向 predicate_probe_templates.json（与 Stage3 推理多模板一致）。
#   若文件不存在或置空，则正样本仅为扁平 JSONL 的 positive 字段（单条）。
#
# 用法（在 ms-swift 仓库根目录）:
#   bash examples/train/embedding/qwen3/qwen3_vl_emb_text_tt.sh
#
# 若报 swift: command not found：脚本会自动改用「PYTHON_BIN -m swift.cli.main」；
#   推荐在含 torch 的环境里: export PYTHON_BIN=$(which python)
#   或先: pip install -e .  生成 swift 命令
#
# 仅重转数据、不训练:
#   RECONVERT=1 SKIP_TRAIN=1 bash examples/train/embedding/qwen3/qwen3_vl_emb_text_tt.sh
#
# 指定本地模型与 GPU（默认四卡 0–3；单卡请 export CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1）:
#   MODEL=/path/to/Qwen3-VL-Embedding-2B bash ...
#
# 离线 / 无 DNS（Failed to resolve www.modelscope.cn）:
#   勿用 Hub 名 Qwen/...，必须用本机已下载目录的绝对路径；脚本若检测到下列本地路径会默认用它。

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"

# 扁平 JSONL：prepare_embedding_train_data.py 生成（image 列可忽略）
FLAT_JSONL="${FLAT_JSONL:-/public/home/xiaojw2025/Workspace/OpenRLHF/train_data/stage3_embedding_train.jsonl}"
# swift 格式：自动由下方转换生成（与「49 谓词负例」模式对应的新默认文件名，避免沿用旧无 negative_messages 缓存）
DATA_JSONL="${DATA_JSONL:-/public/home/xiaojw2025/Workspace/OpenRLHF/train_data/stage3_embedding_train_swift_vg150negs.jsonl}"
# 1=转换时写入 49 个谓词负例，并启用下方 InfoNCE 环境变量；0=仅 query/positive（与旧版一致）
PREDICATE_FULL_NEG="${PREDICATE_FULL_NEG:-1}"
# 谓词多模板 JSON（置空表示不用多正例，仅单条 positive）
PREDICATE_TEMPLATES_JSON="${PREDICATE_TEMPLATES_JSON:-$ROOT/examples/infer/ov_sgg/predicate_probe_templates.json}"

if [[ ! -f "$FLAT_JSONL" ]]; then
  echo "ERROR: FLAT_JSONL not found: $FLAT_JSONL" >&2
  echo "  请先用 OpenRLHF/datamaker/prepare_embedding_train_data.py 生成，或 export FLAT_JSONL=..." >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "${RECONVERT:-0}" == "1" ]] || [[ ! -f "$DATA_JSONL" ]]; then
  echo "==> Converting flat JSONL -> swift InfoNCE: $FLAT_JSONL -> $DATA_JSONL"
  _conv_args=(--input "$FLAT_JSONL" --output "$DATA_JSONL")
  if [[ "$PREDICATE_FULL_NEG" == "1" ]]; then
    _conv_args+=(--predicate-full-negatives)
    echo "    (PREDICATE_FULL_NEG=1: 每样本 49 个谓词探针负例)" >&2
  fi
  if [[ -n "${PREDICATE_TEMPLATES_JSON:-}" ]] && [[ -f "$PREDICATE_TEMPLATES_JSON" ]]; then
    _conv_args+=(--predicate-templates-json "$PREDICATE_TEMPLATES_JSON")
    echo "    (多正样本: $PREDICATE_TEMPLATES_JSON)" >&2
  fi
  "$PYTHON_BIN" examples/train/embedding/qwen3/convert_flat_jsonl_to_swift_infonce.py "${_conv_args[@]}"
fi

if [[ ! -f "$DATA_JSONL" ]]; then
  echo "ERROR: DATA_JSONL not found after convert: $DATA_JSONL" >&2
  exit 1
fi

"$PYTHON_BIN" examples/train/embedding/qwen3/validate_embedding_infonce_jsonl.py "$DATA_JSONL" --strict-text

if [[ "${SKIP_TRAIN:-0}" == "1" ]]; then
  echo "SKIP_TRAIN=1，跳过 swift sft。"
  exit 0
fi

# 默认：Qwen3-VL-Embedding-2B + 四卡 DDP（NPROC_PER_NODE=4 + torchrun，DeepSpeed ZeRO-2）
# 联网 Hub ID 会访问 modelscope.cn；离线请 export MODEL=/本机/模型目录
_LOCAL_EMB2B="/public/home/xiaojw2025/.cache/modelscope/hub/models/Qwen/Qwen3-VL-Embedding-2B"
if [[ -n "${MODEL:-}" ]]; then
  :
elif [[ -f "${_LOCAL_EMB2B}/config.json" ]]; then
  MODEL="$_LOCAL_EMB2B"
  echo "==> 使用本地 MODEL（不访问 modelscope.cn）: $MODEL" >&2
else
  MODEL="Qwen/Qwen3-VL-Embedding-2B"
  echo "WARN: 使用 Hub 模型名，需能解析 www.modelscope.cn；离线请下载后 export MODEL=/绝对路径" >&2
fi
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
INFONCE_TEMPERATURE="${INFONCE_TEMPERATURE:-0.05}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-output/stage3_tt_lora_2b}"
# 四卡时每卡 batch 略保守；显存富余可 export TRAIN_BS=8
TRAIN_BS="${TRAIN_BS:-16}"
EVAL_BS="${EVAL_BS:-16}"

# 未 pip install ms-swift 时 PATH 里没有 swift，需从源码根目录用 Python 入口（与 swift sft 等价）
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if command -v swift &>/dev/null; then
  SWIFT_LAUNCH=(swift)
else
  SWIFT_LAUNCH=("$PYTHON_BIN" -m swift.cli.main)
  echo "Note: 未找到 swift 命令，使用: $PYTHON_BIN -m swift.cli.main（请用已安装 torch/ms-swift 的解释器，可 export PYTHON_BIN=...）" >&2
fi

export CUDA_VISIBLE_DEVICES
export INFONCE_TEMPERATURE
export NPROC_PER_NODE
if [[ "$PREDICATE_FULL_NEG" == "1" ]]; then
  export INFONCE_HARD_NEGATIVES=49
  export INFONCE_USE_BATCH=False
else
  unset INFONCE_HARD_NEGATIVES 2>/dev/null || true
  unset INFONCE_USE_BATCH 2>/dev/null || true
fi

"${SWIFT_LAUNCH[@]}" sft \
    --model "$MODEL" \
    --task_type embedding \
    --tuner_type lora \
    --lora_rank 16 \
    --lora_alpha 32 \
    --learning_rate 5e-6 \
    --target_modules all-linear \
    --dataset "$DATA_JSONL" \
    --attn_impl flash_attn \
    --padding_free true \
    --torch_dtype bfloat16 \
    --load_from_cache_file true \
    --split_dataset_ratio 0.02 \
    --eval_strategy steps \
    --output_dir "$OUTPUT_DIR" \
    --save_steps 200 \
    --eval_steps 200 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --num_train_epochs 2 \
    --max_length 8192 \
    --per_device_train_batch_size "$TRAIN_BS" \
    --per_device_eval_batch_size "$EVAL_BS" \
    --gradient_accumulation_steps 1 \
    --dataloader_num_workers 4 \
    --dataset_num_proc 4 \
    --warmup_ratio 0.05 \
    --loss_type infonce \
    --dataloader_drop_last true \
    --deepspeed zero2
