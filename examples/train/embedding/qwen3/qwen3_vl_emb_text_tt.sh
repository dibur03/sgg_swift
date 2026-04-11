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
#   默认：除 GT 外 49 个谓词各 1 条探针句（--probe-template）。需 INFONCE_HARD_NEGATIVES=49。
#   PREDICATE_NEGATIVES_ALL_TEMPLATES=1：49 个错谓词各展开 predicate_probe_templates.json 中全部模板句
#   （含 family_templates），转换脚本会 padding 至全局等长并写出 ${DATA_JSONL}.infonce_meta.json；
#   训练时从该 meta 读取 INFONCE_HARD_NEGATIVES（条数远大于 49）。
#   均需 INFONCE_USE_BATCH=False（本脚本在 PREDICATE_FULL_NEG=1 时已导出）。
#   每步前向条数 ≈ batch_size×(1 + P 条正例模板 + N 条负例)。全模板下 N 很大易 CUDA OOM：
#   转换阶段 export PREDICATE_NEGATIVES_MAX_PER_PRED=8 PREDICATE_NEGATIVES_MAX_TOTAL=512（示例）并 RECONVERT=1；
#   训练阶段再减小 TRAIN_BS（或 NPROC_PER_NODE=1）、必要时降低 --max_length。
#
# 正样本：默认 POSITIVE_BASIC_PROBE_ONLY=0，且提供 PREDICATE_TEMPLATES_JSON 时用 JSON 多模板正例（与 Stage3 一致）。
#   POSITIVE_BASIC_PROBE_ONLY=1：正例仅一条 --probe-template（默认 The subject is <p> the object.），
#   不展开 JSON 多模板；若仍传入 PREDICATE_TEMPLATES_JSON，负例全模板等逻辑照常从该文件读。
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
# 在已有 LoRA checkpoint 上继续训练（只加载适配器权重，优化器从零开始；与推理 --adapter_path 目录相同）:
#   export LORA_INIT=/path/to/ms-swift/output/.../checkpoint-800
#   export OUTPUT_DIR=output/stage3_tt_lora_2b_round2   # 建议新目录，避免覆盖
#   bash examples/train/embedding/qwen3/qwen3_vl_emb_text_tt.sh
# 要求: --model 与 adapter_config.json 里 base_model_name_or_path 一致；
#       --lora_rank / --lora_alpha 须与该 checkpoint 的 adapter_config 一致，否则加载可能失败。
#
# 离线 / 无 DNS（Failed to resolve www.modelscope.cn）:
#   勿用 Hub 名 Qwen/...，必须用本机已下载目录的绝对路径；脚本若检测到下列本地路径会默认用它。

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
export LORA_INIT=/public/home/xiaojw2025/ms-swift/output/stage3_tt_lora_2b/v31-20260408-165736/checkpoint-2100
export OUTPUT_DIR=/public/home/xiaojw2025/ms-swift/output/stage3_tt_lora_2b_round2 
# 扁平 JSONL：prepare_embedding_train_data.py 生成（image 列可忽略）
FLAT_JSONL="${FLAT_JSONL:-/public/home/xiaojw2025/Workspace/OpenRLHF/train_data/stage3_embedding_train_test.jsonl}"
# swift 格式：自动由下方转换生成（与「49 谓词负例」模式对应的新默认文件名，避免沿用旧无 negative_messages 缓存）
DATA_JSONL="${DATA_JSONL:-/public/home/xiaojw2025/Workspace/OpenRLHF/train_data/stage3_embedding_train_swift_vg150negs_test.jsonl}"
# 1=转换时写入 49 个谓词负例，并启用下方 InfoNCE 环境变量；0=仅 query/positive（与旧版一致）
PREDICATE_FULL_NEG="${PREDICATE_FULL_NEG:-1}"
# 1=每错谓词多模板负例（需 PREDICATE_FULL_NEG=1 且 PREDICATE_TEMPLATES_JSON 有效）；0=每谓词单句负例
PREDICATE_NEGATIVES_ALL_TEMPLATES="${PREDICATE_NEGATIVES_ALL_TEMPLATES:-1}"
# 谓词多模板 JSON（置空表示不用多正例，仅单条 positive）
PREDICATE_TEMPLATES_JSON="${PREDICATE_TEMPLATES_JSON:-$ROOT/examples/infer/ov_sgg/predicate_probe_templates.json}"
# 1=正例仅基础单句探针；0=（有 JSON 时）正例用 JSON 全部模板
POSITIVE_BASIC_PROBE_ONLY="${POSITIVE_BASIC_PROBE_ONLY:-0}"
# 1=针对推理 max-over-templates 优化：每谓词仅用第一条特定模板作为正例锚点（推荐）
POSITIVE_ANCHOR_ONLY="${POSITIVE_ANCHOR_ONLY:-0}"
# 从 CoT 全文中提取指定段落作为 query（full/visual_evidence/ve_summary）
# 推荐 visual_evidence：不含谓词名、聚焦视觉事实，避免 FINAL_SUMMARY 泄露答案
QUERY_SEGMENT="${QUERY_SEGMENT:-full}"
# 全模板负例过多时：转换脚本侧截断/子采样（置空表示不限制，易 OOM）
PREDICATE_NEGATIVES_MAX_PER_PRED="${PREDICATE_NEGATIVES_MAX_PER_PRED:-5}"
PREDICATE_NEGATIVES_MAX_TOTAL="${PREDICATE_NEGATIVES_MAX_TOTAL:-158}"

if [[ ! -f "$FLAT_JSONL" ]]; then
  echo "ERROR: FLAT_JSONL not found: $FLAT_JSONL" >&2
  echo "  请先用 OpenRLHF/datamaker/prepare_embedding_train_data.py 生成，或 export FLAT_JSONL=..." >&2
  exit 1
fi

if [[ "$PREDICATE_NEGATIVES_ALL_TEMPLATES" == "1" ]] && [[ "$PREDICATE_FULL_NEG" != "1" ]]; then
  echo "WARN: PREDICATE_NEGATIVES_ALL_TEMPLATES=1 需要 PREDICATE_FULL_NEG=1，已忽略全模板负例开关" >&2
  PREDICATE_NEGATIVES_ALL_TEMPLATES=0
fi

PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "${RECONVERT:-1}" == "1" ]] || [[ ! -f "$DATA_JSONL" ]]; then
  echo "==> Converting flat JSONL -> swift InfoNCE: $FLAT_JSONL -> $DATA_JSONL"
  _conv_args=(--input "$FLAT_JSONL" --output "$DATA_JSONL")
  if [[ "$PREDICATE_FULL_NEG" == "1" ]]; then
    _conv_args+=(--predicate-full-negatives)
    if [[ "$PREDICATE_NEGATIVES_ALL_TEMPLATES" == "1" ]]; then
      _conv_args+=(--predicate-negatives-all-templates)
      echo "    (PREDICATE_NEGATIVES_ALL_TEMPLATES=1: 每错谓词全部模板句为负例，见 ${DATA_JSONL}.infonce_meta.json)" >&2
    else
      echo "    (PREDICATE_FULL_NEG=1: 每样本 49 条单句谓词探针负例)" >&2
    fi
  fi
  if [[ -n "${PREDICATE_TEMPLATES_JSON:-}" ]] && [[ -f "$PREDICATE_TEMPLATES_JSON" ]]; then
    _conv_args+=(--predicate-templates-json "$PREDICATE_TEMPLATES_JSON")
    if [[ "$POSITIVE_BASIC_PROBE_ONLY" == "1" ]]; then
      echo "    (正例: 单句基础探针；JSON 仍用于: $PREDICATE_TEMPLATES_JSON)" >&2
    else
      echo "    (多正样本: $PREDICATE_TEMPLATES_JSON)" >&2
    fi
  fi
  if [[ "$POSITIVE_ANCHOR_ONLY" == "1" ]]; then
    _conv_args+=(--positive-anchor-only)
    echo "    (正例: anchor-only，每谓词第一条特定模板，针对推理 max 优化)" >&2
  elif [[ "$POSITIVE_BASIC_PROBE_ONLY" == "1" ]]; then
    _conv_args+=(--positive-basic-probe-only)
  fi
  if [[ "$QUERY_SEGMENT" != "full" ]]; then
    _conv_args+=(--query-segment "$QUERY_SEGMENT")
    echo "    (Query 段落: $QUERY_SEGMENT)" >&2
  fi
  if [[ -n "${PREDICATE_NEGATIVES_MAX_PER_PRED}" ]]; then
    _conv_args+=(--predicate-negatives-max-per-predicate "$PREDICATE_NEGATIVES_MAX_PER_PRED")
    echo "    (负例每谓词最多 ${PREDICATE_NEGATIVES_MAX_PER_PRED} 条)" >&2
  fi
  if [[ -n "${PREDICATE_NEGATIVES_MAX_TOTAL}" ]]; then
    _conv_args+=(--predicate-negatives-max-total "$PREDICATE_NEGATIVES_MAX_TOTAL")
    echo "    (负例合并后子采样至多 ${PREDICATE_NEGATIVES_MAX_TOTAL} 条)" >&2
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
TRAIN_BS="${TRAIN_BS:-4}"
EVAL_BS="${EVAL_BS:-4}"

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
  _META_JSON="${DATA_JSONL}.infonce_meta.json"
  if [[ -f "$_META_JSON" ]]; then
    INFONCE_HARD_NEGATIVES="$("$PYTHON_BIN" -c "import json,sys; print(json.load(open(sys.argv[1],encoding='utf-8'))['hard_negatives'])" "$_META_JSON")"
    export INFONCE_HARD_NEGATIVES
    echo "==> INFONCE_HARD_NEGATIVES=$INFONCE_HARD_NEGATIVES (from $_META_JSON)" >&2
  else
    export INFONCE_HARD_NEGATIVES=49
    echo "==> INFONCE_HARD_NEGATIVES=49（未找到 meta，若使用全模板负例请先 RECONVERT=1）" >&2
  fi
  export INFONCE_USE_BATCH=False
else
  unset INFONCE_HARD_NEGATIVES 2>/dev/null || true
  unset INFONCE_USE_BATCH 2>/dev/null || true
fi

# 可选：从已有 LoRA 目录继续微调（ms-swift: --adapters + is_trainable=True）
LORA_INIT="${LORA_INIT:-}"
_SFT_EXTRA=()
if [[ -n "$LORA_INIT" ]]; then
  LORA_INIT="${LORA_INIT%/}"
  LORA_INIT="$(cd "$(dirname "$LORA_INIT")" && pwd)/$(basename "$LORA_INIT")"
  if [[ ! -d "$LORA_INIT" ]]; then
    echo "ERROR: LORA_INIT 不是目录: $LORA_INIT" >&2
    exit 1
  fi
  _has_adapter=0
  if [[ -f "$LORA_INIT/adapter_model.safetensors" ]] || [[ -f "$LORA_INIT/adapter_model.bin" ]]; then
    _has_adapter=1
  elif [[ -f "$LORA_INIT/default/adapter_model.safetensors" ]] || [[ -f "$LORA_INIT/default/adapter_model.bin" ]]; then
    _has_adapter=1
  fi
  if [[ "$_has_adapter" -ne 1 ]]; then
    echo "ERROR: LORA_INIT 下未找到 adapter_model.safetensors / adapter_model.bin: $LORA_INIT" >&2
    exit 1
  fi
  _SFT_EXTRA+=(--adapters "$LORA_INIT")
  echo "==> 继续微调: 加载已有 LoRA --adapters $LORA_INIT（请确认 MODEL 与 adapter_config 中 base 一致、lora_rank/alpha 与 checkpoint 一致）" >&2
fi

"${SWIFT_LAUNCH[@]}" sft \
    --model "$MODEL" \
    --task_type embedding \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --learning_rate 5e-5 \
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
    --save_total_limit 4 \
    --logging_steps 5 \
    --num_train_epochs 1 \
    --max_length 8192 \
    --per_device_train_batch_size "$TRAIN_BS" \
    --per_device_eval_batch_size "$EVAL_BS" \
    --gradient_accumulation_steps 1 \
    --dataloader_num_workers 4 \
    --dataset_num_proc 4 \
    --warmup_ratio 0.05 \
    --loss_type infonce \
    --dataloader_drop_last true \
    --deepspeed zero2 \
    "${_SFT_EXTRA[@]}"
