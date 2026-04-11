"""
场景图关系预测 Stage3 - 使用ms-swift框架

此代码基于VLM2Vec版本迁移而来，使用ms-swift框架进行embedding推理。
Stage3 使用 Stage2 生成的 CoT 描述作为输入进行推理。

处理逻辑：
- 对所有物体进行两两配对预测（包括有GT和无GT的配对）
- 参照 /public/home/xiaojw2025/Workspace/VLM2Vec/embedding/infer/stage3.py 的处理方式
- 评估时只统计有GT的关系
- 默认 PredCls：query / 输出中的物体名与 so_prior 使用 GT class_name
- 加 --sgcls：上述环节改用 --object_pred_json（Stage0 ACC 等）的 pred_class；CoT 仍按 (image_id,subject_id,object_id) 与 GT 类名键兼容 Stage2

简化版：
- 删除 Visual-Gated CoT Fusion 模块
- CoT 段落从 4 段简化为 3 段：VISUAL_EVIDENCE, REASONING_THINKING, FINAL_SUMMARY
- 直接使用完整 CoT 描述进行推理

保存格式（与 eval_stage3_qwen3vl_emb_lora.py 对齐）：
- 默认轻量：仅写入 summary + per_image_all_candidates（每 pair 一条 argmax 谓词 + 精简字段，排除 no relation），供 evaluate_stage3_ovsgg 等使用。
- 完整：加 --full_output，额外写入 per_image_results、mean_recall_per_predicate、all_relations、Top-100、每 pair×50 谓词全量候选。

运行示例：
python predict_scene_graph_recall_stage3.py \
    --model_path Qwen/Qwen3-VL-Embedding-2B \
    --stage2_file /path/to/stage2_results.json \
    --num_gpus 2

加载本机训练的 LoRA（checkpoint 目录内需有 adapter_model.safetensors + adapter_config.json）：
  --model_path 指向训练时的基座（与 adapter_config 里 base_model_name_or_path 一致）
  --adapter_path /path/to/checkpoint-3300

单卡单实例 + pair 批量推理（推荐）：
  --infer_batch_size 32
  --max_batch_size 32   # TransformersEngine 单次 forward 上限，建议 >= infer_batch_size

每 GPU 仅 1 个 worker（多 worker 会重复加载整模；本脚本已强制每卡 1 进程，请用批量参数提速）。

谓词多模板（默认启用，外置 JSON）：
  --predicate_templates_json examples/infer/ov_sgg/predicate_probe_templates.json
  --no_predicate_templates_json   # 退回每谓词单句探针

Level annotation（v4 JSON：relation_families + family_templates，默认追加族级探针句，不改变 50 类谓词）：
  --no_predicate_level_families     # 关闭族级模板，仅保留逐谓词 templates + default_templates

远程 embedding 服务（swift deploy + vLLM 后端，流程对齐 stage2 的 vllm_setup / api_thread）：
  vllm_setup_stage3_embedding.sh
  predict_scene_graph_recall_stage3_api_thread.py

(s_cls,o_cls) 谓词先验（训练集统计，PredCls 合法）：
  python build_so_predicate_prior.py --input VG150/train.json --output so_pair_prior.json
  （支持扁平三元组 train.json 或带 objects/relations 的 test_5000_images.json，脚本自动识别）
  python predict_scene_graph_recall_stage3.py --so_prior_json so_pair_prior.json --so_prior_beta 0.3

SGCLS（物体类用 Stage0 预测，默认 JSON 见 DEFAULT_OBJECT_PRED_JSON）：
  python predict_scene_graph_recall_stage3.py --sgcls \\
    --object_pred_json /path/to/stage0_5000_acc_object_class_results.json
"""

import json
import torch
from PIL import Image
from tqdm import tqdm
import os
import sys
import warnings
from multiprocessing import Process, Queue, Manager
import math
import argparse
import re
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import torch.nn.functional as F

# 添加ms-swift根目录到Python路径，确保能正确导入swift模块
# 脚本位于 examples/infer/ov_sgg/ 目录下，需要向上三级找到ms-swift根目录
script_dir = os.path.dirname(os.path.abspath(__file__))
ms_swift_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
if ms_swift_root not in sys.path:
    sys.path.insert(0, ms_swift_root)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

import evaluate_stage3_ovsgg as ev_ovsgg

# 导入ms-swift推理引擎
from swift.infer_engine import InferRequest, TransformersEngine


def check_flash_attention_support():
    try:
        # 检查是否有可用的GPU
        if not torch.cuda.is_available():
            return False, "CUDA不可用"
        
        # 获取GPU计算能力
        device_capability = torch.cuda.get_device_capability()
        major, minor = device_capability
        compute_capability = major * 10 + minor
        
        # Flash Attention 2需要计算能力 >= 8.0 (Ampere及以上架构)
        if compute_capability >= 80:
            try:
                import flash_attn
                return True, f"支持Flash Attention (GPU计算能力: {major}.{minor})"
            except ImportError:
                return False, f"GPU支持但未安装flash_attn包 (计算能力: {major}.{minor})"
        else:
            return False, f"GPU计算能力不足 (当前: {major}.{minor}, 需要: >= 8.0)"
            
    except Exception as e:
        return False, f"检测失败: {str(e)}"


def configure_attention_backend():
    is_supported, message = check_flash_attention_support()
    
    print("\n" + "="*80)
    print("注意力机制配置")
    print("="*80)
    
    if is_supported:
        print(f"✅ {message}")
        print("   使用: Flash Attention (最快)")
        return "flash_attention_2"
    else:
        print(f"⚠️  {message}")
        
        # 检查PyTorch版本是否支持SDPA
        pytorch_version = torch.__version__
        major, minor = map(int, pytorch_version.split('.')[:2])
        
        if major >= 2:  # PyTorch 2.0+支持SDPA
            print("   降级使用: Scaled Dot Product Attention (SDPA)")
            print("   性能: 中等，但比eager模式快")
            return "sdpa"
        else:
            print("   降级使用: Eager Attention (标准实现)")
            print("   性能: 较慢，但兼容性最好")
            return "eager"
    
    print("="*80 + "\n")


# 配置注意力机制类型
_attn_type = configure_attention_backend()


# 默认配置
STAGE2_OUTPUT_FILE = "/public/home/xiaojw2025/Data/stage2/qwen3_vl_4b/qwen3emb_5000_alltop1_v2.json"
INPUT_FILE = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_5000_images.json"
OUTPUT_FILE = "/public/home/xiaojw2025/Data/stage3/grpo_5000_alltop1_v2_level_v13_sgcls.json"

# 默认使用的GPU数量
NUM_GPUS = None

# 50个谓词列表
PREDICATES = [
    "above", "across", "against", "along", "and", "at", "attached to", "behind",
    "belonging to", "between", "carrying", "covered in", "covering", "eating",
    "flying in", "for", "from", "growing on", "hanging from", "has", "holding",
    "in", "in front of", "laying on", "looking at", "lying on", "made of",
    "mounted on", "near", "of", "on", "on back of", "over", "painted on",
    "parked on", "part of", "playing", "riding", "says", "sitting on",
    "standing on", "to", "under", "using", "walking in", "walking on",
    "watching", "wearing", "wears", "with"
]

# 外置多模板探针（方案 A）：与 PREDICATES 顺序无关，按谓词名字匹配
_OV_SGG_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PREDICATE_TEMPLATES_JSON = os.path.join(_OV_SGG_SCRIPT_DIR, "predicate_probe_templates_v13.json")

# SGCLS：与 evaluate_stage3_sgcls_benchmark.load_object_pred_map_from_stage0_json 同构的 predictions 列表
DEFAULT_OBJECT_PRED_JSON = (
    "/public/home/xiaojw2025/Data/sgcls_results/stage0_5000_acc_object_class_results.json"
)


def load_object_pred_map_stage0(path: str) -> Dict[str, str]:
    """
    加载 Stage0 / ACC 导出的物体分类 JSON，返回 key ``"{image_id}_{object_id}"`` -> pred_class 名。
    """
    with open(path, "r", encoding="utf-8") as f:
        root = json.load(f)
    preds = root.get("predictions")
    if not isinstance(preds, list):
        raise ValueError(f"object_pred_json 需含列表字段 predictions: {path!r}")
    out: Dict[str, str] = {}
    for row in preds:
        if not isinstance(row, dict):
            continue
        iid = row.get("image_id")
        pid = row.get("pred_class")
        oid_raw = row.get("obj_id")
        if iid is None or pid is None or oid_raw is None:
            continue
        s = str(oid_raw)
        if "_" not in s:
            continue
        _, tail = s.rsplit("_", 1)
        try:
            oid = int(tail)
        except ValueError:
            continue
        out[f"{int(iid)}_{oid}"] = str(pid).strip()
    if not out:
        raise ValueError(f"object_pred_json 未解析到任何预测: {path!r}")
    return out


def make_sgcls_object_view(
    obj: Dict[str, Any],
    image_id: Any,
    pred_map: Dict[str, str],
) -> Dict[str, Any]:
    """浅拷贝物体，将 class_name 换为 pred_map 中的预测类（SGCLS query / 输出 / so_prior）。"""
    key = f"{int(image_id)}_{obj['id']}"
    pc = pred_map.get(key)
    if pc is None or not str(pc).strip():
        pc = str(obj.get("class_name", "")).strip()
    view = dict(obj)
    view["class_name"] = str(pc).strip()
    return view


def format_bbox_as_special_token(bbox, normalize=True, original_width=1024, original_height=1024):
    """将边界框转换为Qwen2-VL/Qwen3-VL的special token格式"""
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        x1, y1, x2, y2 = bbox
        
        if normalize:
            x1_norm = int((x1 / original_width) * 1000)
            y1_norm = int((y1 / original_height) * 1000)
            x2_norm = int((x2 / original_width) * 1000)
            y2_norm = int((y2 / original_height) * 1000)
            
            x1_norm = max(0, min(x1_norm, 999))
            y1_norm = max(0, min(y1_norm, 999))
            x2_norm = max(0, min(x2_norm, 999))
            y2_norm = max(0, min(y2_norm, 999))
            
            x1_norm, x2_norm = min(x1_norm, x2_norm), max(x1_norm, x2_norm)
            y1_norm, y2_norm = min(y1_norm, y2_norm), max(y1_norm, y2_norm)
            
            if x1_norm == x2_norm:
                x2_norm = min(x1_norm + 1, 999)
            if y1_norm == y2_norm:
                y2_norm = min(y1_norm + 1, 999)
            
            return f"<|box_start|>({x1_norm}, {y1_norm}), ({x2_norm}, {y2_norm})<|box_end|>"
    return ""


def format_object_with_ref(object_label):
    return f"<|object_ref_start|>{object_label}<|object_ref_end|>"


def load_stage2_cot_data(stage2_file):
    """
    加载stage2的输出文件，建立(image_id, subject_id, object_id) -> CoT描述的映射
    同时支持使用类别名的向后兼容格式
    
    Returns:
        dict: {(image_id, subject_id, object_id): cot_description} 或 {(image_id, subject, object): cot_description}
    """
    print(f"📖 正在加载Stage2 CoT数据: {stage2_file}")
    try:
        with open(stage2_file, 'r', encoding='utf-8') as f:
            stage2_data = json.load(f)
    except FileNotFoundError:
        print(f"❌ 错误: Stage2文件不存在: {stage2_file}")
        raise
    except json.JSONDecodeError as e:
        print(f"❌ 错误: Stage2文件JSON格式错误: {stage2_file} (error: {str(e)})")
        raise
    except Exception as e:
        print(f"❌ 错误: 加载Stage2文件失败: {stage2_file} (error: {str(e)})")
        raise
    
    cot_map = {}
    results = stage2_data.get('results', [])
    skipped_empty_cot = 0  # 统计跳过的空cot数量
    
    for result in results:
        image_id = result['image_id']
        subject_id = result.get('subject_id', None)
        object_id = result.get('object_id', None)
        subject = result['subject'].strip()  # 去除可能的空格
        object_name = result['object'].strip()  # 去除可能的空格
        cot_description = result.get('stage2_generated_description', '').strip()
        
        # 如果cot_description为空，跳过该条目，不添加到cot_map
        if not cot_description:
            skipped_empty_cot += 1
            continue
        
        # 优先使用物体ID创建key（区分同名物体）
        if subject_id is not None and object_id is not None:
            # 使用物体ID作为key
            key_formats = [
                (str(image_id), subject_id, object_id),  # 字符串image_id
                (image_id, subject_id, object_id),  # 原始image_id格式
            ]
            # 如果image_id是字符串且可转换为整数，也添加整数key
            if isinstance(image_id, str) and image_id.isdigit():
                key_formats.append((int(image_id), subject_id, object_id))
            
            for key_format in key_formats:
                cot_map[key_format] = cot_description
        else:
            # 向后兼容：使用类别名作为key
            key_formats = [
                (str(image_id), subject, object_name),  # 字符串image_id
                (image_id, subject, object_name),  # 原始image_id格式
            ]
            if isinstance(image_id, str) and image_id.isdigit():
                key_formats.append((int(image_id), subject, object_name))
            
            for key_format in key_formats:
                cot_map[key_format] = cot_description
    
    unique_entries = len(results)
    valid_entries = unique_entries - skipped_empty_cot
    total_keys = len(cot_map)
    print(f"   ✓ 加载了 {valid_entries} 个有效CoT描述（共 {total_keys} 个key格式）")
    if skipped_empty_cot > 0:
        print(f"   ⚠️  跳过了 {skipped_empty_cot} 个空CoT描述")
    return cot_map


def extract_cot_segments(generated_text):
    """
    从生成的 CoT 文本中提取 3 个段落（简化版）
    
    Args:
        generated_text (str): stage2 生成的完整 CoT 文本
    
    Returns:
        list[str]: 3 个段落的文本列表，按顺序为：
                  [VISUAL_EVIDENCE, REASONING_THINKING, FINAL_SUMMARY]
    """
    segments = []
    
    # 定义 3 个段落的正则表达式模式
    patterns = [
        r'<VISUAL_EVIDENCE>(.*?)</VISUAL_EVIDENCE>',
        r'<REASONING_THINKING>(.*?)</REASONING_THINKING>',
    ]
    
    # 提取前 2 个段落
    segment_names = ["VISUAL_EVIDENCE", "REASONING_THINKING"]
    for idx, pattern in enumerate(patterns):
        match = re.search(pattern, generated_text, re.DOTALL | re.IGNORECASE)
        if match:
            segment_text = match.group(1).strip()
            if segment_text:
                segments.append(segment_text)
            else:
                # 如果某个段落为空，使用占位符
                print(f"⚠️  警告: CoT段落 {segment_names[idx]} 为空，使用[EMPTY]占位符")
                segments.append("[EMPTY]")
        else:
            # 如果某个段落缺失，使用占位符
            print(f"⚠️  警告: CoT段落 {segment_names[idx]} 缺失，使用[MISSING]占位符")
            segments.append("[MISSING]")
    
    # 特殊处理 FINAL_SUMMARY：如果没有闭合标签，则匹配到文本末尾
    final_pattern_with_close = r'<FINAL_SUMMARY>(.*?)</FINAL_SUMMARY>'
    final_pattern_without_close = r'<FINAL_SUMMARY>(.*?)$'
    
    # 先尝试匹配完整的标签
    match = re.search(final_pattern_with_close, generated_text, re.DOTALL | re.IGNORECASE)
    if match:
        segment_text = match.group(1).strip()
        if segment_text:
            segments.append(segment_text)
        else:
            print(f"⚠️  警告: CoT段落 FINAL_SUMMARY 为空，使用[EMPTY]占位符")
            segments.append("[EMPTY]")
    else:
        # 如果没有闭合标签，匹配到文本末尾
        match = re.search(final_pattern_without_close, generated_text, re.DOTALL | re.IGNORECASE)
        if match:
            segment_text = match.group(1).strip()
            if segment_text:
                segments.append(segment_text)
            else:
                segments.append("[EMPTY]")
        else:
            # 如果连开始标签都没有，使用占位符
            print(f"⚠️  警告: CoT段落 FINAL_SUMMARY 完全缺失，使用[MISSING]占位符")
            segments.append("[MISSING]")
    
    return segments


# ---------------------------------------------------------------------------
# Query 段落提取（与训练侧 convert_flat_jsonl_to_swift_infonce 完全对齐）
# ---------------------------------------------------------------------------
_COT_RE = {
    "ve": re.compile(r"<VISUAL_EVIDENCE>(.*?)</VISUAL_EVIDENCE>", re.DOTALL | re.IGNORECASE),
    "fs": re.compile(r"<FINAL_SUMMARY>(.*?)(?:</FINAL_SUMMARY>|$)", re.DOTALL | re.IGNORECASE),
}

QUERY_SEGMENT_CHOICES = ("full", "visual_evidence", "ve_summary", "final_summary")


def extract_query_segment(full_query: str, segment: str) -> str:
    """从 CoT 全文中提取指定段落，与训练数据转换脚本保持一致。

    segment:
      full             — 原始全文
      visual_evidence  — 仅 VISUAL_EVIDENCE（不含谓词名，聚焦视觉事实）
      ve_summary       — VISUAL_EVIDENCE + FINAL_SUMMARY
      final_summary    — 仅 FINAL_SUMMARY
    """
    if segment == "full":
        return full_query.strip()
    parts: List[str] = []
    if segment in ("visual_evidence", "ve_summary"):
        m = _COT_RE["ve"].search(full_query)
        if m and m.group(1).strip():
            parts.append(m.group(1).strip())
    if segment in ("ve_summary", "final_summary"):
        m = _COT_RE["fs"].search(full_query)
        if m and m.group(1).strip():
            parts.append(m.group(1).strip())
    return "\n".join(parts) if parts else full_query.strip()


def load_predicate_template_lists(
    json_path: str,
    predicates: List[str],
    use_predicate_level_families: bool = True,
) -> List[List[str]]:
    """
    从外置 JSON 读取每个谓词的多条探针句；支持句内占位符 {predicate}。
    若文件不存在或某谓词无 templates 条目，则使用 JSON 内 default_templates。

    Level annotation（scheme B）：relation_families + family_templates 将「族级 / 层级」句式
    追加到对应谓词探针列表末尾，不改变 PREDICATES 标签空间，仅增强 embedding 语义。
    设 use_predicate_level_families=False 可消融（仅用 per-predicate templates + defaults）。
    所有谓词使用同一套合并规则：逐词 templates（或 default_templates）+ 可选的族级 family_templates。
    """
    default_single = ["The subject is {predicate} the object"]
    if not json_path or not os.path.isfile(json_path):
        return [[t.format(predicate=p) for t in default_single] for p in predicates]
    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    defaults = cfg.get("default_templates") or default_single
    per = cfg.get("templates") or {}

    # 谓词 -> 族名（Level annotation / 粗粒度层级）
    pred_to_family: Dict[str, str] = {}
    if use_predicate_level_families:
        for fam, plist in (cfg.get("relation_families") or {}).items():
            if not isinstance(plist, list):
                continue
            for pred in plist:
                pred_to_family[str(pred).strip()] = str(fam).strip()
    family_templates = (cfg.get("family_templates") or {}) if use_predicate_level_families else {}

    out: List[List[str]] = []
    for p in predicates:
        lines: List[str] = []
        if p in per and isinstance(per[p], list) and len(per[p]) > 0:
            for raw in per[p]:
                s = str(raw).strip()
                if "{predicate}" in s:
                    s = s.replace("{predicate}", p)
                lines.append(s)
        else:
            lines = [t.format(predicate=p) for t in defaults]

        fam = pred_to_family.get(p)
        if fam and fam in family_templates and isinstance(family_templates[fam], list):
            for raw in family_templates[fam]:
                s = str(raw).strip()
                if "{predicate}" in s:
                    s = s.replace("{predicate}", p)
                lines.append(s)

        seen = set()
        uniq: List[str] = []
        for s in lines:
            if s and s not in seen:
                seen.add(s)
                uniq.append(s)
        out.append(uniq if uniq else [f"The subject is {p} the object"])
    return out


def _infer_embeddings_chunked(engine, infer_requests: List, chunk_size: int = 128) -> List:
    """避免单次 batch 过大导致 OOM。"""
    all_resp = []
    n = len(infer_requests)
    for start in range(0, n, chunk_size):
        chunk = infer_requests[start : start + chunk_size]
        all_resp.extend(engine.infer(chunk))
    return all_resp


def precompute_predicate_vectors(
    engine,
    predicates,
    progress_queue=None,
    gpu_id=None,
    templates_json_path: Optional[str] = None,
    infer_chunk_size: int = 128,
    use_predicate_level_families: bool = True,
):
    """
    预计算谓词探针向量。支持外置多模板：每个谓词多条句子，编码后与查询取 max 相似度。

    Args:
        templates_json_path: predicate_probe_templates.json；为 None 或文件不存在时用单句默认。
        use_predicate_level_families: 是否合并 JSON 中 relation_families + family_templates（Level annotation）。

    Returns:
        dict: mode, emb [P, T_max, D], mask [P, T_max], templates_json_path, num_templates_per_predicate
    """
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 开始预计算谓词向量..."))

    use_file = bool(templates_json_path) and os.path.isfile(templates_json_path)
    template_lists = load_predicate_template_lists(
        templates_json_path if use_file else "",
        predicates,
        use_predicate_level_families=use_predicate_level_families,
    )

    if use_file:
        if progress_queue is not None and gpu_id is not None:
            n_lines = sum(len(t) for t in template_lists)
            lvl = "含 level families" if use_predicate_level_families else "不含 level families"
            progress_queue.put(
                (gpu_id, f"GPU{gpu_id}: 多模板模式（{lvl}），{len(predicates)} 谓词 / {n_lines} 条探针句")
            )
    else:
        if progress_queue is not None and gpu_id is not None:
            progress_queue.put((gpu_id, f"GPU{gpu_id}: 单模板模式（JSON 未指定或不存在）"))

    infer_requests = []
    index_map = []
    for pi, texts in enumerate(template_lists):
        for ti, predicate_text in enumerate(texts):
            infer_requests.append(
                InferRequest(messages=[{"role": "user", "content": predicate_text}])
            )
            index_map.append((pi, ti))

    resp_list = _infer_embeddings_chunked(engine, infer_requests, chunk_size=infer_chunk_size)

    num_p = len(predicates)
    counts = [len(t) for t in template_lists]
    t_max = max(counts) if counts else 1
    dim = len(resp_list[0].data[0].embedding)
    emb = torch.zeros(num_p, t_max, dim, dtype=torch.float32)
    mask = torch.zeros(num_p, t_max, dtype=torch.float32)

    for resp, (pi, ti) in zip(resp_list, index_map):
        vec = torch.tensor(resp.data[0].embedding, dtype=torch.float32)
        emb[pi, ti] = vec
        mask[pi, ti] = 1.0

    pack = {
        "mode": "multi_template" if (use_file or max(counts) > 1) else "single_template",
        "emb": emb,
        "mask": mask,
        "templates_json_path": os.path.abspath(templates_json_path) if use_file else None,
        "num_templates_per_predicate": counts,
        "use_predicate_level_families": bool(use_predicate_level_families),
    }

    if progress_queue is not None and gpu_id is not None:
        progress_queue.put(
            (
                gpu_id,
                f"GPU{gpu_id}: 谓词向量预计算完成, emb shape: {tuple(emb.shape)}, T_max={t_max}",
            )
        )

    return pack


# 全局标志，用于跟踪是否是第一次推理
_first_inference_printed = False


def lookup_cot_description(
    cot_map: Dict,
    image_id: Any,
    subject_id: Any,
    object_id: Any,
    subject_name: str,
    object_name: str,
) -> Optional[str]:
    """与主循环一致的 CoT key 查找顺序。"""
    key_formats: List[Tuple] = [
        (str(image_id), subject_id, object_id),
        (image_id, subject_id, object_id),
    ]
    if isinstance(image_id, str) and image_id.isdigit():
        key_formats.append((int(image_id), subject_id, object_id))
    key_formats.extend(
        [
            (str(image_id), subject_name, object_name),
            (image_id, subject_name, object_name),
        ]
    )
    if isinstance(image_id, str) and image_id.isdigit():
        key_formats.append((int(image_id), subject_name, object_name))
    for key_format in key_formats:
        if key_format and key_format in cot_map:
            return cot_map[key_format]
    return None


def build_pair_query_text(
    subject_obj: Dict[str, Any],
    object_obj: Dict[str, Any],
    cot_description: str,
    original_width: int,
    original_height: int,
    use_original_query: bool,
    query_segment: str = "full",
) -> str:
    query_text = extract_query_segment(cot_description, query_segment)
    if not use_original_query:
        return query_text
    subj_ref = format_object_with_ref(subject_obj["class_name"])
    obj_ref = format_object_with_ref(object_obj["class_name"])
    subj_bbox_token = format_bbox_as_special_token(
        subject_obj["bbox"],
        normalize=True,
        original_width=original_width,
        original_height=original_height,
    )
    obj_bbox_token = format_bbox_as_special_token(
        object_obj["bbox"],
        normalize=True,
        original_width=original_width,
        original_height=original_height,
    )
    coordinate_prefix = (
        f"In the given image, the subject {subj_ref} is located at {subj_bbox_token},"
        f"the object{obj_ref} is located at {obj_bbox_token}."
    )
    return f"{coordinate_prefix}{query_text}"


def _predicate_vectors_to_device(
    predicate_vectors: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> Any:
    """将 CPU 上的谓词向量搬到 GPU，供批量点积复用。"""
    if predicate_vectors is None:
        return None
    if isinstance(predicate_vectors, dict) and "emb" in predicate_vectors:
        out = dict(predicate_vectors)
        out["emb"] = predicate_vectors["emb"].to(device=device, dtype=dtype)
        out["mask"] = predicate_vectors["mask"].to(device=device, dtype=dtype)
        return out
    if torch.is_tensor(predicate_vectors):
        return predicate_vectors.to(device=device, dtype=dtype)
    return predicate_vectors


def _apply_zscore(best_sim: torch.Tensor) -> torch.Tensor:
    """对 [B, P] 的 pair-level 最高相似度做行级 Z-score 归一化。
    每个 pair 内部：z_i = (s_i - mean) / max(std, eps)，
    使 pair 间分数从"绝对相似度"变为"谓词在该 pair 内的相对突出度"。
    """
    mu = best_sim.mean(dim=-1, keepdim=True)
    std = best_sim.std(dim=-1, keepdim=True).clamp(min=1e-6)
    return (best_sim - mu) / std


class SOPairPrior:
    """P(predicate | subject_class, object_class) 的 log 先验，键为 subject\\tobject（tab）。"""

    def __init__(self, pair_logp: Dict[str, List[float]]):
        self.pair_logp = pair_logp

    def batch_log_boost(
        self,
        batch_metas: List[Dict[str, Any]],
        beta: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """返回 [B, P]，每行为 beta * log P(pred_i|s_cls,o_cls)；未知 (s,o) 为全 0。"""
        if beta <= 0:
            return None
        B = len(batch_metas)
        P = len(PREDICATES)
        out = torch.zeros(B, P, device=device, dtype=dtype)
        for b, m in enumerate(batch_metas):
            s = str(m["subject_obj"].get("class_name", "")).strip()
            o = str(m["object_obj"].get("class_name", "")).strip()
            key = f"{s}\t{o}"
            vec = self.pair_logp.get(key)
            if vec is not None and len(vec) == P:
                out[b] = torch.tensor(vec, device=device, dtype=dtype) * float(beta)
        return out


def load_so_pair_prior_json(path: str) -> SOPairPrior:
    """加载 build_so_predicate_prior.py 生成的 JSON。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    jp: List[str] = list(data.get("predicates") or [])
    raw_pairs = data.get("pair_logp") or {}
    if jp == list(PREDICATES):
        pair_logp = {str(k): [float(x) for x in v] for k, v in raw_pairs.items()}
    else:
        if set(jp) != set(PREDICATES):
            raise ValueError(
                f"so_prior JSON 中 predicates 与脚本 PREDICATES 集合不一致 "
                f"(仅示例: extra={sorted(set(jp) - set(PREDICATES))[:3]})"
            )
        col_idx = [jp.index(p) for p in PREDICATES]
        pair_logp = {}
        for k, vec in raw_pairs.items():
            if len(vec) != len(jp):
                continue
            pair_logp[str(k)] = [float(vec[j]) for j in col_idx]
    return SOPairPrior(pair_logp)


def batched_predicate_scores_from_embeddings(
    q: torch.Tensor,
    pv_dev: Any,
    score_calibration: str = "raw",
    prior_log_boost: Optional[torch.Tensor] = None,
) -> List[List[Dict[str, Any]]]:
    """
    q: [B, D] 已与 pv_dev 同 device/dtype。
    score_calibration: "raw"=原始 cosine, "zscore"=pair 内 Z-score 归一化。
    prior_log_boost: 可选 [B,P]，在 zscore 之前加到 best_sim（通常为 beta*log P(pred|s_cls,o_cls)）。
    返回长度 B 的列表，每项为 50 个 {predicate, similarity}。
    """
    if pv_dev is None:
        raise ValueError("batched 推理需要预计算 predicate_vectors")
    B = q.shape[0]
    if isinstance(pv_dev, dict) and "emb" in pv_dev:
        emb = pv_dev["emb"]
        mask = pv_dev["mask"]
        dots = torch.einsum("ptd,bd->bpt", emb, q)
        dots = dots.masked_fill(mask < 0.5, float("-inf"))
        best_sim, _ = dots.max(dim=-1)
    else:
        pred_mat = pv_dev
        best_sim = torch.matmul(q, pred_mat.T)

    if prior_log_boost is not None:
        if prior_log_boost.shape != best_sim.shape:
            raise ValueError(
                f"prior_log_boost shape {tuple(prior_log_boost.shape)} != {tuple(best_sim.shape)}"
            )
        best_sim = best_sim + prior_log_boost.to(device=best_sim.device, dtype=best_sim.dtype)

    if score_calibration == "zscore":
        best_sim = _apply_zscore(best_sim)

    out: List[List[Dict[str, Any]]] = []
    for b in range(B):
        out.append(
            [
                {"predicate": PREDICATES[i], "similarity": best_sim[b, i].item()}
                for i in range(len(PREDICATES))
            ]
        )
    return out


def predict_relation(engine, image_path, subject_obj, object_obj, 
                     original_width, original_height, cot_description, predicate_vectors=None,
                     use_original_query=False, use_image=False, query_segment="full",
                     so_prior: Optional[SOPairPrior] = None, so_prior_beta: float = 0.0):
    """
    预测关系，使用stage2的CoT描述（简化版：无 CoT Fusion）
    
    Args:
        engine: TransformersEngine实例
        image_path: 图片路径
        subject_obj: 主体对象信息
        object_obj: 客体对象信息
        original_width: 图片宽度
        original_height: 图片高度
        cot_description: stage2生成的CoT描述文本
        predicate_vectors: 预计算谓词向量：dict(emb [P,T,D], mask) 多模板 max；或旧版 [P,D] tensor
        use_original_query: 是否在cot_description前加上原始query
        use_image: 是否使用图像
        query_segment: CoT 段落选择（full/visual_evidence/ve_summary），需与训练对齐
        so_prior: 可选 (s_cls,o_cls) 谓词 log 先验
        so_prior_beta: 先验权重，final += beta * log P(pred|s_cls,o_cls)
    """
    global _first_inference_printed
    
    # 如果CoT描述为空，跳过该样本
    if not cot_description or not cot_description.strip():
        print(f"⚠️  警告: CoT描述为空，跳过该样本 (image_path: {image_path})")
        return None
    
    query_text = build_pair_query_text(
        subject_obj,
        object_obj,
        cot_description,
        original_width,
        original_height,
        use_original_query,
        query_segment=query_segment,
    )
    
    # 决定是否加载图像
    image = None
    if use_image:
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"⚠️  错误: 无法加载图像 {image_path}: {str(e)}，将不使用图像")
            image = None
    
    # 构建推理请求
    infer_request = InferRequest(
        messages=[{
            'role': 'user',
            'content': query_text
        }],
        images=[image] if image else None
    )
    
    # 执行推理
    try:
        resp_list = engine.infer([infer_request])
        qry_embedding = torch.tensor(resp_list[0].data[0].embedding)
        
        # 打印第一条推理的调试信息
        if not _first_inference_printed:
            print("\n" + "="*80)
            print("第一条推理的输入和输出")
            print("="*80)
            print(f"\n【输入信息】")
            print(f"  image_path: {image_path}")
            print(f"  subject: {subject_obj['class_name']} (bbox: {subject_obj['bbox']})")
            print(f"  object: {object_obj['class_name']} (bbox: {object_obj['bbox']})")
            print(f"  use_image: {use_image}")
            print(f"  use_original_query: {use_original_query}")
            print(f"\n【CoT描述文本（前500字符）】")
            print(f"  {query_text[:500]}..." if len(query_text) > 500 else f"  {query_text}")
            print(f"\n【Embedding输出】")
            print(f"  embedding shape: {qry_embedding.shape}")
            print(f"  embedding dtype: {qry_embedding.dtype}")
            print(f"  embedding sample (first 10 values): {qry_embedding[:10].cpu().tolist()}")
            print("="*80 + "\n")
            
    except Exception as e:
        print(f"❌ 推理失败: {str(e)}")
        return None
    
    # 计算与所有谓词的相似度
    predicate_scores = []
    
    if predicate_vectors is not None:
        q = qry_embedding
        if q.dim() > 1:
            q = q.reshape(-1)
        if isinstance(predicate_vectors, dict) and "emb" in predicate_vectors:
            emb = predicate_vectors["emb"]
            mask = predicate_vectors["mask"]
            emb = emb.to(device=q.device, dtype=q.dtype)
            mask = mask.to(device=q.device, dtype=q.dtype)
            # [P, T, D] · [D] -> [P, T]
            dots = torch.einsum("ptd,d->pt", emb, q)
            dots = dots.masked_fill(mask < 0.5, float("-inf"))
            best_sim, _ = dots.max(dim=-1)
            for i, predicate in enumerate(PREDICATES):
                predicate_scores.append(
                    {"predicate": predicate, "similarity": best_sim[i].item()}
                )
        else:
            # 旧版 [num_predicates, hidden_dim]
            for i, predicate in enumerate(PREDICATES):
                similarity = (q * predicate_vectors[i].to(device=q.device, dtype=q.dtype)).sum()
                predicate_scores.append(
                    {"predicate": predicate, "similarity": similarity.item()}
                )
    else:
        # 原始方法：逐个编码谓词（保持向后兼容）
        for predicate in PREDICATES:
            pred_request = InferRequest(messages=[{
                'role': 'user',
                'content': f"The subject is {predicate} the object"
            }])
            pred_resp = engine.infer([pred_request])
            pred_embedding = torch.tensor(pred_resp[0].data[0].embedding)
            
            similarity = (qry_embedding * pred_embedding).sum()
            predicate_scores.append({
                'predicate': predicate,
                'similarity': similarity.item()
            })

    if so_prior is not None and so_prior_beta > 0:
        s_cls = str(subject_obj.get("class_name", "")).strip()
        o_cls = str(object_obj.get("class_name", "")).strip()
        vec = so_prior.pair_logp.get(f"{s_cls}\t{o_cls}")
        if vec and len(vec) == len(PREDICATES):
            for i, ps in enumerate(predicate_scores):
                ps["similarity"] = float(ps["similarity"]) + so_prior_beta * float(vec[i])
    
    # 打印第一条推理的最终输出（Top-10谓词）
    if not _first_inference_printed:
        print("\n" + "="*80)
        print("第一条推理的最终输出（Top-10谓词）")
        print("="*80)
        sorted_scores = sorted(predicate_scores, key=lambda x: x['similarity'], reverse=True)
        for i, score in enumerate(sorted_scores[:10], 1):
            print(f"  {i:2d}. {score['predicate']:20s}: {score['similarity']:.6f}")
        print("="*80 + "\n")
        _first_inference_printed = True  # 设置标志，避免后续重复打印
    
    return predicate_scores


def collapse_to_pair_top1_minimal(
    candidates: List[Dict[str, Any]],
    exclude_no_relation: bool = True,
) -> List[Dict[str, Any]]:
    """
    与 evaluate_stage3_ovsgg.collapse_per_pair_top1 规则一致，但每条只保留评测所需字段：
    subject_id, object_id, subject, object, predicted_predicate, similarity。
    """
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        groups[ev_ovsgg._pair_key(c)].append(c)
    collapsed: List[Dict[str, Any]] = []
    for rows in groups.values():
        pool = rows
        if exclude_no_relation:
            pool = [r for r in rows if r.get("predicted_predicate") != "no relation"]
        if not pool:
            continue
        best = max(pool, key=lambda x: float(x.get("similarity", 0.0)))
        collapsed.append(
            {
                "subject_id": best.get("subject_id"),
                "object_id": best.get("object_id"),
                "subject": best.get("subject", ""),
                "object": best.get("object", ""),
                "predicted_predicate": best.get("predicted_predicate"),
                "similarity": float(best.get("similarity", 0.0)),
            }
        )
    return collapsed


def calculate_recall_at_k_per_image(image_candidate_predictions, k=50):
    """计算单张图片的recall@k"""
    # 获取该图片中所有GT关系（只统计relation_idx >= 0的，排除-1）
    gt_relations = set()
    for pred in image_candidate_predictions:
        if pred['has_gt'] and pred['relation_idx'] >= 0:
            gt_relations.add(pred['relation_idx'])
    
    # 第一步：过滤掉no relation的预测（从所有候选中）
    non_bg_candidates = []
    for pred in image_candidate_predictions:
        if pred.get('predicted_predicate') != 'no relation':
            non_bg_candidates.append(pred)
    
    # 第二步：按相似度排序，取top-k
    predictions_sorted = sorted(non_bg_candidates, key=lambda x: x['similarity'], reverse=True)
    actual_k = min(k, len(predictions_sorted))
    top_k_predictions = predictions_sorted[:actual_k]
    
    # 第三步：在top-k中，只对GT关系对进行评估，统计召回的关系（去重）
    recalled_relations = set()
    for pred in top_k_predictions:
        if pred['relation_idx'] in gt_relations and pred['is_correct']:
            recalled_relations.add(pred['relation_idx'])
    
    # 总GT关系数
    total_gt_relations = len(gt_relations)
    
    recall = len(recalled_relations) / total_gt_relations if total_gt_relations > 0 else 0.0
    
    # 统计总预测对数（包括无GT的配对）
    total_pairs = len(set((pred['subject'], pred['object']) for pred in image_candidate_predictions))
    gt_pairs = len(set((pred['subject'], pred['object']) for pred in image_candidate_predictions if pred['has_gt']))
    
    return {
        'recall@k': recall,
        'k': k,
        'actual_k': actual_k,
        'recalled_relations': len(recalled_relations),
        'total_gt_relations': total_gt_relations,
        'total_candidates': len(image_candidate_predictions),
        'top_k_candidates': len(top_k_predictions),
        'total_pairs': total_pairs,
        'gt_pairs': gt_pairs,
        'non_gt_pairs': total_pairs - gt_pairs
    }


def calculate_mean_recall_per_predicate(per_image_candidates, predicates, k=50):
    """计算每个谓词类别的mean recall@50"""
    # 初始化每个谓词的统计
    predicate_stats = {pred: {'hit': 0, 'total': 0} for pred in predicates}
    
    for image_id, candidates in per_image_candidates.items():
        # 获取该图片中所有GT关系
        gt_relations = set()
        for cand in candidates:
            if cand['relation_idx'] >= 0:
                gt_relations.add(cand['relation_idx'])
        
        # 第一步：过滤掉no relation的预测
        non_bg_candidates = []
        for cand in candidates:
            if cand.get('predicted_predicate') != 'no relation':
                non_bg_candidates.append(cand)
        
        # 第二步：按相似度排序，取top-k
        predictions_sorted = sorted(non_bg_candidates, key=lambda x: x['similarity'], reverse=True)
        actual_k = min(k, len(predictions_sorted))
        top_k_predictions = predictions_sorted[:actual_k]
        
        # 统计该图片中每个谓词类别的GT
        gt_predicates_in_image = {}
        recalled_predicates_in_image = {}
        
        for cand in candidates:
            if not cand['has_gt'] or cand['relation_idx'] == -1:
                continue
                
            gt_pred = cand['gt_predicate']
            relation_idx = cand['relation_idx']
            
            # 统计GT（每个关系只算一次）
            if relation_idx not in gt_predicates_in_image:
                gt_predicates_in_image[relation_idx] = gt_pred
                predicate_stats[gt_pred]['total'] += 1
        
        # 第三步：在top-k中统计召回的谓词
        for cand in top_k_predictions:
            if cand['relation_idx'] in gt_relations and cand['is_correct']:
                relation_idx = cand['relation_idx']
                gt_pred = cand['gt_predicate']
                
                # 每个关系只算一次召回
                if relation_idx not in recalled_predicates_in_image:
                    recalled_predicates_in_image[relation_idx] = gt_pred
                    predicate_stats[gt_pred]['hit'] += 1
    
    # 计算每个谓词的recall
    per_predicate_recall = {}
    valid_predicates = []
    
    for pred in predicates:
        total = predicate_stats[pred]['total']
        hit = predicate_stats[pred]['hit']
        
        if total > 0:
            recall = hit / total
            per_predicate_recall[pred] = {
                'recall': recall,
                'hit': hit,
                'total': total
            }
            valid_predicates.append(recall)
        else:
            per_predicate_recall[pred] = {
                'recall': 0.0,
                'hit': 0,
                'total': 0
            }
    
    # 计算mean recall（只对有GT的类别计算）
    mean_recall = sum(valid_predicates) / len(valid_predicates) if valid_predicates else 0.0
    
    return {
        'mean_recall@k': mean_recall,
        'k': k,
        'per_predicate_recall': per_predicate_recall,
        'num_valid_predicates': len(valid_predicates),
        'total_predicates': len(predicates)
    }


def calculate_average_recall_at_k(per_image_candidates, k=50):
    """计算所有图片的平均recall@k"""
    per_image_results = []
    total_recall = 0.0
    valid_images = 0
    
    for image_id, candidates in per_image_candidates.items():
        # 计算该图片的recall
        img_result = calculate_recall_at_k_per_image(candidates, k)
        img_result['image_id'] = image_id
        per_image_results.append(img_result)
        
        total_recall += img_result['recall@k']
        valid_images += 1
    
    # 计算平均recall
    avg_recall = total_recall / valid_images if valid_images > 0 else 0.0
    
    # 统计总体信息
    total_gt_relations = sum(r['total_gt_relations'] for r in per_image_results)
    total_recalled_relations = sum(r['recalled_relations'] for r in per_image_results)
    
    # 统计候选数不足k的图片数量
    images_with_insufficient_candidates = sum(1 for r in per_image_results if r['actual_k'] < k)
    
    return {
        'avg_recall@k': avg_recall,
        'k': k,
        'total_images': valid_images,
        'total_gt_relations': total_gt_relations,
        'total_recalled_relations': total_recalled_relations,
        'images_with_insufficient_candidates': images_with_insufficient_candidates,
        'per_image_results': per_image_results
    }


def _run_batch_dual_fusion(
    engine,
    batch_metas: List[Dict[str, Any]],
    _batch_reqs_unused,
    pv_dev: Any,
    torch_device: torch.device,
    score_calibration: str,
    fusion_alpha: float,
    use_image: bool,
    image_pil,
    use_original_query: bool,
    gt_relations_map: Dict,
    image_id: Any,
    image_candidates: List[Dict[str, Any]],
    append_pair_results: Callable,
    so_prior: Optional[SOPairPrior],
    so_prior_beta: float,
) -> None:
    """双粒度查询融合：为每个 pair 分别编码 VE 和 FS 段，加权融合后打分。"""
    global _first_inference_printed
    ve_requests: List = []
    fs_requests: List = []

    for meta in batch_metas:
        cot = meta["cot_description"]
        ve_text = extract_query_segment(cot, "visual_evidence")
        fs_text = extract_query_segment(cot, "final_summary")
        if not ve_text.strip() or not fs_text.strip():
            ve_text = fs_text = extract_query_segment(cot, "full")
        ve_requests.append(
            InferRequest(
                messages=[{"role": "user", "content": ve_text}],
                images=[image_pil] if (use_image and image_pil) else None,
            )
        )
        fs_requests.append(
            InferRequest(
                messages=[{"role": "user", "content": fs_text}],
                images=[image_pil] if (use_image and image_pil) else None,
            )
        )

    all_reqs = ve_requests + fs_requests
    resp_all = _infer_embeddings_chunked(engine, all_reqs, chunk_size=max(1, len(all_reqs)))
    n = len(ve_requests)
    ve_resps = resp_all[:n]
    fs_resps = resp_all[n:]

    ve_stack = torch.stack(
        [torch.tensor(r.data[0].embedding, dtype=torch.float16) for r in ve_resps]
    ).to(torch_device)
    fs_stack = torch.stack(
        [torch.tensor(r.data[0].embedding, dtype=torch.float16) for r in fs_resps]
    ).to(torch_device)

    q_fused = fusion_alpha * F.normalize(ve_stack, dim=-1) + (1 - fusion_alpha) * F.normalize(fs_stack, dim=-1)
    q_fused = F.normalize(q_fused, dim=-1)

    plb = None
    if so_prior is not None and so_prior_beta > 0:
        plb = so_prior.batch_log_boost(batch_metas, so_prior_beta, torch_device, torch.float16)

    scores_list = batched_predicate_scores_from_embeddings(
        q_fused, pv_dev, score_calibration=score_calibration, prior_log_boost=plb,
    )

    if not _first_inference_printed and batch_metas:
        m0 = batch_metas[0]
        print("\n" + "=" * 80)
        print("第一条推理（双粒度融合 dual_ve_fs）")
        print("=" * 80)
        print(f"  image_path: {m0['image_path']}")
        print(f"  subject: {m0['subject_obj']['class_name']}")
        print(f"  object: {m0['object_obj']['class_name']}")
        print(f"  fusion_alpha (VE weight): {fusion_alpha}")
        print(f"  score_calibration: {score_calibration}")
        print(f"  VE emb norm: {ve_stack[0].norm().item():.4f}, FS emb norm: {fs_stack[0].norm().item():.4f}")
        print(f"  Fused emb norm: {q_fused[0].norm().item():.4f}")
        top10 = sorted(scores_list[0], key=lambda x: x["similarity"], reverse=True)[:10]
        for i, s in enumerate(top10, 1):
            print(f"  {i:2d}. {s['predicate']:20s}: {s['similarity']:.6f}")
        print("=" * 80 + "\n")
        _first_inference_printed = True

    for meta, scores in zip(batch_metas, scores_list):
        append_pair_results(
            meta["subject_id"], meta["object_id"],
            meta["subject_obj"], meta["object_obj"],
            scores, gt_relations_map, image_id, image_candidates,
        )


def process_data_shard(
    gpu_id,
    worker_id,
    data_shard,
    model_path,
    adapter_path,
    attn_impl,
    cot_map,
    predicate_vectors_dict,
    gpu_predicate_locks,
    result_queue,
    progress_queue,
    use_original_query=False,
    use_image=False,
    predicate_templates_json: Optional[str] = None,
    predicate_infer_chunk_size: int = 128,
    use_predicate_level_families: bool = True,
    infer_batch_size: int = 32,
    max_batch_size: int = 32,
    query_segment: str = "full",
    score_calibration: str = "raw",
    query_fusion: str = "single",
    fusion_alpha: float = 0.5,
        so_prior_path: str = "",
        so_prior_beta: float = 0.0,
        sgcls: bool = False,
        object_pred_map: Optional[Dict[str, str]] = None,
):
    """
    在指定 GPU 上由 worker_id 进程处理 data_shard（Stage3 版本）。

    每卡仅应启动一个 worker：单进程内对「有 CoT 的 pair」做 engine.infer 批量前向，显存只保留一份模型。
    谓词向量预计算一次写入 predicate_vectors_dict[gpu_id]（多卡时各卡各算一次）。

    Args:
        gpu_predicate_locks: 长度等于 GPU 数的 Manager Lock 列表，一把锁对应一块卡上的谓词预计算互斥。
        predicate_templates_json: 外置谓词探针 JSON；None 则单句模板。
        predicate_infer_chunk_size: 预计算谓词 embedding 时的 infer 批大小。
        use_predicate_level_families: 是否启用 JSON 内 relation_families + family_templates。
        infer_batch_size: 每张图内 pair 推理的批大小（一次 engine.infer 最多本数）。
        max_batch_size: 传给 TransformersEngine，应 >= infer_batch_size。
        score_calibration: "raw"=原始 cosine, "zscore"=pair 内 Z-score 归一化。
        query_fusion: "single"=单段, "dual_ve_fs"=VE+FS 双粒度融合。
        fusion_alpha: dual_ve_fs 融合权重，alpha*VE + (1-alpha)*FS。
        so_prior_path: build_so_predicate_prior.py 生成的 JSON 路径；空则关闭。
        so_prior_beta: 先验权重 beta（sim += beta * log P(pred|s_cls,o_cls)）。
        sgcls: 为 True 时用 object_pred_map 替换各物体的 class_name（PredCls 为 False）。
        object_pred_map: ``"{image_id}_{obj_id}"`` -> 预测类名；仅 sgcls 时非 None。
    """
    worker_tag = f"{gpu_id}:{worker_id}"
    device = f'cuda:{gpu_id}'
    torch_device = torch.device(device)
    torch.cuda.set_device(gpu_id)

    try:
        progress_queue.put((worker_tag, f"GPU{gpu_id} worker{worker_id}: 开始加载模型..."))

        ib = max(1, int(infer_batch_size))
        mbs = max(1, int(max_batch_size))
        if mbs < ib:
            mbs = ib

        engine_kw = dict(
            task_type='embedding',
            torch_dtype=torch.float16,
            attn_impl=attn_impl,
            device_map={'': gpu_id},
            max_batch_size=mbs,
        )
        if adapter_path:
            engine_kw['adapters'] = [adapter_path]
        engine = TransformersEngine(model_path, **engine_kw)

        with gpu_predicate_locks[gpu_id]:
            if gpu_id not in predicate_vectors_dict:
                predicate_vectors = precompute_predicate_vectors(
                    engine,
                    PREDICATES,
                    progress_queue=progress_queue,
                    gpu_id=gpu_id,
                    templates_json_path=predicate_templates_json,
                    infer_chunk_size=predicate_infer_chunk_size,
                    use_predicate_level_families=use_predicate_level_families,
                )
                predicate_vectors_dict[gpu_id] = {
                    k: (v.cpu() if torch.is_tensor(v) else v)
                    for k, v in predicate_vectors.items()
                }
            else:
                progress_queue.put(
                    (worker_tag, f"GPU{gpu_id} worker{worker_id}: 使用本卡已预计算的谓词向量")
                )

        predicate_vectors = predicate_vectors_dict[gpu_id]
        pv_dev = _predicate_vectors_to_device(
            predicate_vectors, torch_device, dtype=torch.float16
        )

        so_prior_obj: Optional[SOPairPrior] = None
        _sp = (so_prior_path or "").strip()
        if _sp and so_prior_beta > 0:
            _abs_sp = os.path.abspath(os.path.expanduser(_sp))
            if os.path.isfile(_abs_sp):
                try:
                    so_prior_obj = load_so_pair_prior_json(_abs_sp)
                    progress_queue.put(
                        (
                            worker_tag,
                            f"GPU{gpu_id} w{worker_id}: 已加载 (s,o) 谓词先验 {_abs_sp} beta={so_prior_beta}",
                        )
                    )
                except Exception as e:
                    progress_queue.put(
                        (
                            worker_tag,
                            f"⚠️  GPU{gpu_id} w{worker_id}: 加载 so_prior 失败，将忽略: {e}",
                        )
                    )
            else:
                progress_queue.put(
                    (
                        worker_tag,
                        f"⚠️  GPU{gpu_id} w{worker_id}: so_prior 文件不存在: {_abs_sp}",
                    )
                )

        # 处理该GPU的数据分片
        per_image_candidates = {}
        all_relations_info = []
        processed_images = 0
        total_images = len(data_shard)
        missing_cot_count = 0  # 统计没有CoT描述的样本数
        total_pairs_checked = 0  # 统计检查的配对总数

        # 发送开始处理的消息
        progress_queue.put(
            (worker_tag, f"GPU{gpu_id} worker{worker_id}: 开始处理 {total_images} 张图片 (pair batch={ib}, engine max_batch={mbs})")
        )

        for img_idx, img_data in enumerate(data_shard):
            image_id = img_data["image_id"]
            image_path = img_data["image_path"]
            objects = img_data["objects"]
            relations = img_data["relations"]

            # 检查图像是否存在
            if not os.path.exists(image_path):
                progress_queue.put(
                    (worker_tag, f"⚠️  GPU{gpu_id} w{worker_id}: 图像不存在 {image_path}")
                )
                continue

            need_image_meta = use_original_query or use_image
            original_width, original_height = 1024, 1024
            image_pil = None
            if need_image_meta:
                try:
                    with Image.open(image_path) as img:
                        original_width, original_height = img.size
                        if use_image:
                            image_pil = img.convert("RGB")
                except Exception as e:
                    progress_queue.put(
                        (
                            worker_tag,
                            f"⚠️  GPU{gpu_id} w{worker_id}: 无法读取图像 {image_path}: {str(e)}",
                        )
                    )
                    continue

            # 物体映射：SGCLS 下推理用预测类名，CoT 查找仍用 GT 类名（兼容 Stage2 的 id / 名称键）
            obj_dict_gt = {obj["id"]: obj for obj in objects}
            if sgcls and object_pred_map is not None:
                obj_dict = {
                    oid: make_sgcls_object_view(o, image_id, object_pred_map)
                    for oid, o in obj_dict_gt.items()
                }
            else:
                obj_dict = obj_dict_gt

            # 初始化该图片的候选列表
            image_candidates = []
            image_relation_idx = 0

            def append_pair_results(
                subject_id: Any,
                object_id: Any,
                subject_obj: Dict[str, Any],
                object_obj: Dict[str, Any],
                predicate_scores: List[Dict[str, Any]],
                gt_relations_map: Dict,
                image_id: Any,
                image_candidates: List[Dict[str, Any]],
            ) -> None:
                nonlocal image_relation_idx
                has_gt = (subject_id, object_id) in gt_relations_map
                gt_predicates = gt_relations_map.get((subject_id, object_id), [])
                if has_gt:
                    for gt_predicate in gt_predicates:
                        all_relations_info.append(
                            {
                                "relation_idx": -1,
                                "image_id": image_id,
                                "image_relation_idx": image_relation_idx,
                                "subject_id": subject_id,
                                "object_id": object_id,
                                "subject": subject_obj["class_name"],
                                "object": object_obj["class_name"],
                                "gt_predicate": gt_predicate,
                            }
                        )
                        image_relation_idx += 1
                relation_idx_start = image_relation_idx - len(gt_predicates) if has_gt else -1
                for pred_score in predicate_scores:
                    is_correct = bool(has_gt and pred_score["predicate"] in gt_predicates)
                    relation_idx = -1
                    if is_correct and has_gt:
                        for idx, gt_pred in enumerate(gt_predicates):
                            if gt_pred == pred_score["predicate"]:
                                relation_idx = relation_idx_start + idx
                                break
                    image_candidates.append(
                        {
                            "relation_idx": relation_idx,
                            "global_relation_idx": -1,
                            "image_id": image_id,
                            "subject_id": subject_id,
                            "object_id": object_id,
                            "subject": subject_obj["class_name"],
                            "object": object_obj["class_name"],
                            "gt_predicate": gt_predicates[0] if gt_predicates else None,
                            "gt_predicates": gt_predicates,
                            "predicted_predicate": pred_score["predicate"],
                            "similarity": pred_score["similarity"],
                            "is_correct": is_correct,
                            "has_gt": has_gt,
                        }
                    )

            # 创建GT关系映射
            gt_relations_map = {}
            for relation in relations:
                subject_id = relation["subject_id"]
                object_id = relation["object_id"]
                gt_predicate = relation["predicate"]
                if (subject_id, object_id) not in gt_relations_map:
                    gt_relations_map[(subject_id, object_id)] = []
                gt_relations_map[(subject_id, object_id)].append(gt_predicate)

            # 对所有物体进行两两配对：先收集有 CoT 的 pair，再批量 infer
            object_ids = list(obj_dict.keys())
            pending_metas: List[Dict[str, Any]] = []
            pending_requests: List[InferRequest] = []

            def flush_pending() -> None:
                nonlocal pending_metas, pending_requests
                global _first_inference_printed
                if not pending_metas:
                    return
                batch_metas = pending_metas
                batch_reqs = pending_requests
                pending_metas = []
                pending_requests = []

                def run_one_one() -> None:
                    nonlocal missing_cot_count
                    for meta, req in zip(batch_metas, batch_reqs):
                        scores = predict_relation(
                            engine,
                            meta["image_path"],
                            meta["subject_obj"],
                            meta["object_obj"],
                            meta["original_width"],
                            meta["original_height"],
                            meta["cot_description"],
                            predicate_vectors=predicate_vectors,
                            use_original_query=use_original_query,
                            use_image=use_image,
                            query_segment=query_segment,
                            so_prior=so_prior_obj,
                            so_prior_beta=so_prior_beta,
                        )
                        if scores is None:
                            missing_cot_count += 1
                            continue
                        append_pair_results(
                            meta["subject_id"],
                            meta["object_id"],
                            meta["subject_obj"],
                            meta["object_obj"],
                            scores,
                            gt_relations_map,
                            image_id,
                            image_candidates,
                        )

                try:
                    if query_fusion == "dual_ve_fs":
                        _run_batch_dual_fusion(
                            engine, batch_metas, batch_reqs, pv_dev, torch_device,
                            score_calibration, fusion_alpha, use_image, image_pil,
                            use_original_query, gt_relations_map, image_id,
                            image_candidates, append_pair_results,
                            so_prior_obj, so_prior_beta,
                        )
                    else:
                        resp_list = engine.infer(batch_reqs)
                        q_stack = torch.stack(
                            [torch.tensor(r.data[0].embedding, dtype=torch.float16) for r in resp_list]
                        ).to(torch_device)
                        plb = None
                        if so_prior_obj is not None and so_prior_beta > 0:
                            plb = so_prior_obj.batch_log_boost(
                                batch_metas, so_prior_beta, torch_device, torch.float16
                            )
                        scores_list = batched_predicate_scores_from_embeddings(
                            q_stack,
                            pv_dev,
                            score_calibration=score_calibration,
                            prior_log_boost=plb,
                        )

                        if not _first_inference_printed and batch_metas:
                            m0 = batch_metas[0]
                            q0 = q_stack[0]
                            qt = m0["query_text"]
                            print("\n" + "=" * 80)
                            print("第一条推理的输入和输出（批量模式：展示批内第 1 条）")
                            print("=" * 80)
                            print(f"\n【输入信息】")
                            print(f"  image_path: {m0['image_path']}")
                            print(
                                f"  subject: {m0['subject_obj']['class_name']} (bbox: {m0['subject_obj']['bbox']})"
                            )
                            print(
                                f"  object: {m0['object_obj']['class_name']} (bbox: {m0['object_obj']['bbox']})"
                            )
                            print(f"  use_image: {use_image}")
                            print(f"  use_original_query: {use_original_query}")
                            print(f"  score_calibration: {score_calibration}")
                            print(f"\n【CoT描述文本（前500字符）】")
                            print(f"  {qt[:500]}..." if len(qt) > 500 else f"  {qt}")
                            print(f"\n【Embedding输出】")
                            print(f"  embedding shape: {tuple(q0.shape)}")
                            print(f"  embedding dtype: {q0.dtype}")
                            print(f"  embedding sample (first 10 values): {q0[:10].detach().cpu().tolist()}")
                            print("=" * 80 + "\n")
                            top10 = sorted(scores_list[0], key=lambda x: x["similarity"], reverse=True)[:10]
                            print("\n" + "=" * 80)
                            print("第一条推理的最终输出（Top-10谓词）")
                            print("=" * 80)
                            for i, score in enumerate(top10, 1):
                                print(f"  {i:2d}. {score['predicate']:20s}: {score['similarity']:.6f}")
                            print("=" * 80 + "\n")
                            _first_inference_printed = True

                        for meta, scores in zip(batch_metas, scores_list):
                            append_pair_results(
                                meta["subject_id"],
                                meta["object_id"],
                                meta["subject_obj"],
                                meta["object_obj"],
                                scores,
                                gt_relations_map,
                                image_id,
                                image_candidates,
                            )
                except Exception as e:
                    progress_queue.put(
                        (
                            worker_tag,
                            f"⚠️  GPU{gpu_id} w{worker_id}: 批量 infer 失败，回退逐条: {str(e)}",
                        )
                    )
                    run_one_one()

            for i, subject_id in enumerate(object_ids):
                for j, object_id in enumerate(object_ids):
                    if i == j:
                        continue

                    subject_obj = obj_dict[subject_id]
                    object_obj = obj_dict[object_id]

                    subject_name_gt = obj_dict_gt[subject_id]["class_name"].strip()
                    object_name_gt = obj_dict_gt[object_id]["class_name"].strip()
                    total_pairs_checked += 1

                    cot_description = lookup_cot_description(
                        cot_map,
                        image_id,
                        subject_id,
                        object_id,
                        subject_name_gt,
                        object_name_gt,
                    )
                    if not cot_description or not cot_description.strip():
                        missing_cot_count += 1
                        continue

                    query_text = build_pair_query_text(
                        subject_obj,
                        object_obj,
                        cot_description,
                        original_width,
                        original_height,
                        use_original_query,
                        query_segment=query_segment,
                    )
                    pending_metas.append(
                        {
                            "subject_id": subject_id,
                            "object_id": object_id,
                            "subject_obj": subject_obj,
                            "object_obj": object_obj,
                            "cot_description": cot_description,
                            "query_text": query_text,
                            "image_path": image_path,
                            "original_width": original_width,
                            "original_height": original_height,
                        }
                    )
                    pending_requests.append(
                        InferRequest(
                            messages=[{"role": "user", "content": query_text}],
                            images=[image_pil] if image_pil else None,
                        )
                    )
                    if len(pending_metas) >= ib:
                        flush_pending()

            flush_pending()

            per_image_candidates[image_id] = image_candidates

            processed_images += 1

            # 更新进度（每5张图片更新一次）
            if processed_images % 5 == 0 or processed_images == total_images:
                pct = processed_images * 100 // total_images if total_images else 100
                progress_queue.put(
                    (
                        worker_tag,
                        f"GPU{gpu_id} worker{worker_id}: 已处理 {processed_images}/{total_images} 张 ({pct}%)",
                    )
                )

        result_queue.put({
            'gpu_id': gpu_id,
            'worker_id': worker_id,
            'per_image_candidates': per_image_candidates,
            'all_relations_info': all_relations_info,
            'missing_cot_count': missing_cot_count,
            'total_pairs_checked': total_pairs_checked,
        })

        progress_queue.put(
            (worker_tag, f"✅ GPU{gpu_id} worker{worker_id}: 完成 {processed_images} 张图片")
        )

    except Exception as e:
        import traceback
        error_msg = (
            f"❌ 错误: GPU{gpu_id} worker{worker_id} 处理失败: {str(e)}\n{traceback.format_exc()}"
        )
        result_queue.put({
            'gpu_id': gpu_id,
            'worker_id': worker_id,
            'error': error_msg,
        })
        progress_queue.put((worker_tag, error_msg))


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='Stage3: 使用Stage2的CoT数据进行场景图关系预测 (ms-swift版本)')
    parser.add_argument('--num_gpus', type=int, default=None,
                        help='指定使用的GPU数量（默认：使用所有可用GPU）')
    parser.add_argument('--input_file', type=str, default=None,
                        help='输入文件路径（默认：使用配置文件中的INPUT_FILE）')
    parser.add_argument('--stage2_file', type=str, default=None,
                        help='Stage2输出文件路径（默认：使用配置文件中的STAGE2_OUTPUT_FILE）')
    parser.add_argument('--output_file', type=str, default=None,
                        help='输出文件路径（默认：使用配置文件中的OUTPUT_FILE）')
    parser.add_argument('--use_original_query', action='store_true', default=False,
                        help='是否在cot_description前加上原始query（默认：False）')
    parser.add_argument('--use_image', action='store_true', default=False,
                        help='是否使用图像（默认：False）')
    parser.add_argument('--model_path', type=str, default='/public/home/xiaojw2025/.cache/modelscope/hub/models/Qwen/Qwen3-VL-Embedding-2B',
                        help='基座模型路径（须与 LoRA 的 adapter_config.json 中 base_model_name_or_path 一致）')
    parser.add_argument(
        '--adapter_path',
        type=str,
        default="",
        help='可选：ms-swift/PEFT 保存的 LoRA 目录（含 adapter_model.safetensors）。不传则仅用基座。',
    )
    parser.add_argument(
        '--predicate_templates_json',
        type=str,
        default=DEFAULT_PREDICATE_TEMPLATES_JSON,
        help=f'外置谓词多模板 JSON（方案 A），默认: {DEFAULT_PREDICATE_TEMPLATES_JSON}',
    )
    parser.add_argument(
        '--no_predicate_templates_json',
        action='store_true',
        help='不使用外置 JSON，每个谓词仅一句 The subject is <p> the object',
    )
    parser.add_argument(
        '--query_segment',
        choices=QUERY_SEGMENT_CHOICES,
        default='full',
        help='从 CoT 全文中提取指定段落作为 embedding query（full=全文, '
        'visual_evidence=仅 VISUAL_EVIDENCE, ve_summary=VE+FINAL_SUMMARY）。'
        '需与训练时 --query-segment 设置一致',
    )
    parser.add_argument(
        '--predicate_infer_chunk_size',
        type=int,
        default=128,
        help='预计算谓词向量时 engine.infer 分块大小，防止 OOM',
    )
    parser.add_argument(
        '--no_predicate_level_families',
        action='store_true',
        default=False,
        help='禁用谓词 JSON 中的 Level annotation（不追加 relation_families + family_templates 族级句）',
    )
    parser.add_argument(
        '--full_output',
        action='store_true',
        default=False,
        help='完整 JSON：含 per_image_results、mean_recall_per_predicate、all_relations、Top-100、每 pair×50 谓词全量；默认关闭=轻量，仅 summary + per_image_all_candidates（每 pair 一条 argmax，字段精简），与 eval_stage3_qwen3vl_emb_lora 一致',
    )
    parser.add_argument(
        '--num_workers_per_gpu',
        type=int,
        default=1,
        help='已废弃：本脚本强制每 GPU 仅 1 个 worker（单实例 + 批量推理）。传入 >1 将被忽略并告警。',
    )
    parser.add_argument(
        '--infer_batch_size',
        type=int,
        default=32,
        help='每张图内有 CoT 的物体对，一次 engine.infer 合并的最大条数（默认 32；OOM 可调小）',
    )
    parser.add_argument(
        '--max_batch_size',
        type=int,
        default=32,
        help='TransformersEngine.max_batch_size，应 >= infer_batch_size（默认与 infer_batch_size 相同）',
    )
    parser.add_argument(
        '--score_calibration',
        choices=('raw', 'zscore'),
        default='raw',
        help='pair 级打分校准：raw=原始 cosine，zscore=pair 内 Z-score 归一化'
             '（使 pair 间排序基于谓词的相对突出度而非绝对相似度）',
    )
    parser.add_argument(
        '--query_fusion',
        choices=('single', 'dual_ve_fs'),
        default='single',
        help='查询融合策略：single=单段 query（由 --query_segment 控制），'
             'dual_ve_fs=双粒度 VE+FS embedding 加权融合（推理量翻倍）',
    )
    parser.add_argument(
        '--fusion_alpha',
        type=float,
        default=0.5,
        help='dual_ve_fs 融合权重：alpha*VE + (1-alpha)*FS。默认 0.5',
    )
    parser.add_argument(
        '--so_prior_json',
        type=str,
        default='/public/home/xiaojw2025/Data/stage3/so_pair_prior_vg150_train.json',
        help='(s_cls,o_cls) 谓词 log 先验 JSON（build_so_predicate_prior.py 生成）；'
             '空字符串表示关闭。须用训练/验证集统计，勿在测试集上调 beta。',
    )
    parser.add_argument(
        '--so_prior_beta',
        type=float,
        default=0.02,
        help='先验权重：在 zscore 之前 sim[p] += beta * log P(p|s_cls,o_cls)。0=关闭',
    )
    parser.add_argument(
        '--sgcls',
        action='store_true',
        default=True,
        help='SGCLS：物体类别使用 --object_pred_json 的 pred_class（query / 输出字段 subject、object / so_prior）；'
             '默认关闭即 PredCls（GT class_name）。CoT 仍按 (image_id,subj_id,obj_id) 与 GT 名称查找 Stage2。',
    )
    parser.add_argument(
        '--object_pred_json',
        type=str,
        default="/public/home/xiaojw2025/Data/sgcls_results/stage0_5000_acc_object_class_results.json",
        help=f'仅在与 --sgcls 同时使用时加载；Stage0 格式 predictions[].obj_id/image_id/pred_class。默认: {DEFAULT_OBJECT_PRED_JSON}',
    )
    args = parser.parse_args()
    
    # 确定使用的GPU数量
    num_gpus_to_use = args.num_gpus
    if num_gpus_to_use is None:
        num_gpus_to_use = os.environ.get('NUM_GPUS')
        if num_gpus_to_use is not None:
            num_gpus_to_use = int(num_gpus_to_use)
        else:
            num_gpus_to_use = NUM_GPUS
    
    # 确定输入输出文件
    input_file = args.input_file if args.input_file else INPUT_FILE
    stage2_file = args.stage2_file if args.stage2_file else STAGE2_OUTPUT_FILE
    output_file = args.output_file if args.output_file else OUTPUT_FILE
    
    print("="*80)
    print("Stage3: 使用Stage2的CoT数据进行场景图关系预测 (ms-swift框架)")
    print("="*80)
    print(f"\n配置选项:")
    print(f"  LoRA: {args.adapter_path or '无（仅基座）'}")
    print(f"  使用原始query: {'是' if args.use_original_query else '否'}")
    print(f"  使用图像: {'是' if args.use_image else '否'}")
    tmpl_path = None if args.no_predicate_templates_json else args.predicate_templates_json
    use_lvl = not args.no_predicate_level_families
    print(f"  谓词探针模板: {'单句模式' if tmpl_path is None else tmpl_path}")
    print(f"  Level annotation (族级模板): {'开' if use_lvl and tmpl_path else '关'}")
    print(f"  Query 段落: {args.query_segment}")
    print(f"  谓词 infer chunk: {args.predicate_infer_chunk_size}")
    print(f"  结果保存: {'完整 (--full_output)' if args.full_output else '轻量（仅 summary + pair-top1 精简 per_image_all_candidates）'}")
    nwp_req = max(1, int(args.num_workers_per_gpu))
    nwp = 1
    if nwp_req > 1:
        print(
            "  ⚠️  --num_workers_per_gpu>1 已忽略：本脚本为单卡单实例，请用 --infer_batch_size / --max_batch_size 提速"
        )
    ibs = max(1, int(args.infer_batch_size))
    mbs = max(1, int(args.max_batch_size))
    if mbs < ibs:
        mbs = ibs
        print(f"  ⚠️  max_batch_size 已上调为 infer_batch_size={ibs}")
    print(f"  pair 批量 infer_batch_size: {ibs}")
    print(f"  TransformersEngine max_batch_size: {mbs}")
    print(f"  每 GPU worker 数: {nwp}（固定单实例）")
    print(f"  打分校准: {args.score_calibration}")
    print(f"  查询融合: {args.query_fusion}" + (f" (alpha={args.fusion_alpha})" if args.query_fusion == "dual_ve_fs" else ""))
    _spj = (args.so_prior_json or "").strip()
    print(f"  (s,o) 谓词先验: {_spj or '关闭'}  beta={args.so_prior_beta}")
    print(f"  设定: {'SGCLS（物体类来自 object_pred_json）' if args.sgcls else 'PredCls（物体类=GT）'}")
    if args.sgcls:
        print(f"  object_pred_json: {args.object_pred_json}")
    print("="*80)

    object_pred_map: Optional[Dict[str, str]] = None
    if args.sgcls:
        _opj = os.path.abspath(os.path.expanduser((args.object_pred_json or "").strip()))
        if not _opj or not os.path.isfile(_opj):
            print(f"❌ 错误: --sgcls 需要有效的 --object_pred_json 文件: {_opj!r}")
            return
        try:
            object_pred_map = load_object_pred_map_stage0(_opj)
            print(f"\n📖 SGCLS 已加载物体预测: {_opj}（{len(object_pred_map)} 条）")
        except Exception as e:
            print(f"❌ 错误: 加载 object_pred_json 失败: {e}")
            return

    # 检测可用GPU数量
    if not torch.cuda.is_available():
        print("❌ 错误: 未检测到CUDA设备")
        return
    
    total_gpus = torch.cuda.device_count()
    print(f"\n🔍 检测到 {total_gpus} 个GPU设备")
    for i in range(total_gpus):
        gpu_name = torch.cuda.get_device_name(i)
        print(f"   GPU {i}: {gpu_name}")
    
    # 确定实际使用的GPU数量
    if num_gpus_to_use is None:
        num_gpus = total_gpus
        print(f"\n✅ 使用所有 {num_gpus} 个GPU")
    else:
        num_gpus = min(num_gpus_to_use, total_gpus)
        if num_gpus_to_use > total_gpus:
            print(f"\n⚠️  警告: 请求使用 {num_gpus_to_use} 个GPU，但只有 {total_gpus} 个可用，将使用 {num_gpus} 个GPU")
        else:
            print(f"\n✅ 使用指定的 {num_gpus} 个GPU (GPU 0-{num_gpus-1})")
    
    # 加载Stage2的CoT数据
    cot_map = load_stage2_cot_data(stage2_file)
    
    # 加载数据
    print(f"\n📖 正在加载数据: {input_file}")
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"❌ 错误: 输入文件不存在: {input_file}")
        return
    except json.JSONDecodeError as e:
        print(f"❌ 错误: 输入文件JSON格式错误: {input_file} (error: {str(e)})")
        return
    except Exception as e:
        print(f"❌ 错误: 加载输入文件失败: {input_file} (error: {str(e)})")
        return
    
    total_images = len(data)
    total_relations = sum(len(img['relations']) for img in data)
    print(f"   加载了 {total_images} 张图片，共 {total_relations} 个关系")
    
    # 准备模型参数
    model_path = args.model_path
    adapter_path = args.adapter_path
    if adapter_path:
        adapter_path = os.path.abspath(os.path.expanduser(adapter_path))
        if not os.path.isdir(adapter_path):
            print(f"❌ 错误: --adapter_path 不是目录: {adapter_path}")
            return
        ac = os.path.join(adapter_path, 'adapter_model.safetensors')
        if not os.path.isfile(ac):
            print(f"❌ 错误: LoRA 目录缺少 adapter_model.safetensors: {adapter_path}")
            return
    print(f"\n🤖 模型路径: {model_path}")
    if adapter_path:
        print(f"   LoRA 适配器: {adapter_path}")
    print(f"   注意力机制: {_attn_type}")
    
    num_workers_per_gpu = nwp

    print(
        f"\n📊 数据分片: {total_images} 张图 → {num_gpus} 块 GPU，每卡 {num_workers_per_gpu} 个 worker（单实例批量）"
    )
    if total_images == 0:
        print("❌ 错误: 输入数据为空，无法进行分片")
        return
    if num_gpus == 0:
        print("❌ 错误: 没有可用的GPU，无法进行分片")
        return

    data_jobs: List[Tuple[int, int, List]] = []
    images_per_gpu = math.ceil(total_images / num_gpus)
    for g in range(num_gpus):
        g_start = g * images_per_gpu
        g_end = min((g + 1) * images_per_gpu, total_images)
        chunk = data[g_start:g_end]
        if len(chunk) == 0:
            print(f"   GPU {g}: 0 张（跳过）")
            continue
        sub_n = max(1, math.ceil(len(chunk) / num_workers_per_gpu))
        n_sub = 0
        for w in range(num_workers_per_gpu):
            ws = w * sub_n
            we = min((w + 1) * sub_n, len(chunk))
            sub = chunk[ws:we]
            if len(sub) > 0:
                data_jobs.append((g, w, sub))
                n_sub += 1
        print(
            f"   GPU {g}: {len(chunk)} 张 (索引 {g_start}-{g_end - 1}) → {n_sub} 个进程子分片"
        )

    if not data_jobs:
        print("❌ 错误: 没有可分配的数据分片")
        return

    print(
        f"\n🚀 启动 {len(data_jobs)} 个推理进程（{num_gpus} GPU × 每卡 {num_workers_per_gpu} worker）...\n"
    )

    predicate_templates_json = None if args.no_predicate_templates_json else args.predicate_templates_json

    manager = Manager()
    predicate_vectors_dict = manager.dict()
    shared_cot_map = manager.dict(cot_map)
    gpu_predicate_locks = [manager.Lock() for _ in range(num_gpus)]
    result_queue = manager.Queue()
    progress_queue = manager.Queue()

    processes = []
    for gpu_id, worker_id, shard in data_jobs:
        p = Process(
            target=process_data_shard,
            args=(
                gpu_id,
                worker_id,
                shard,
                model_path,
                adapter_path,
                _attn_type,
                shared_cot_map,
                predicate_vectors_dict,
                gpu_predicate_locks,
                result_queue,
                progress_queue,
                args.use_original_query,
                args.use_image,
                predicate_templates_json,
                args.predicate_infer_chunk_size,
                not args.no_predicate_level_families,
                ibs,
                mbs,
                args.query_segment,
                args.score_calibration,
                args.query_fusion,
                args.fusion_alpha,
                args.so_prior_json,
                args.so_prior_beta,
                args.sgcls,
                object_pred_map,
            ),
        )
        p.start()
        processes.append(p)
        print(f"   ✅ 启动 GPU{gpu_id} worker{worker_id}（{len(shard)} 张图）")
    
    completed_workers: Set[Tuple[int, int]] = set()
    progress_messages: Dict[str, str] = {}

    def print_progress():
        updated = False
        while not progress_queue.empty():
            try:
                key, message = progress_queue.get_nowait()
                progress_messages[str(key)] = message
                updated = True
            except Exception:
                break
        if updated:
            for tag in sorted(progress_messages.keys()):
                print(f"   {progress_messages[tag]}", flush=True)

    print("\n📈 推理进度:")
    all_results: Dict[Tuple[int, int], Dict] = {}
    import time
    last_print_time = time.time()
    print_interval = 0.5

    while len(completed_workers) < len(processes):
        current_time = time.time()

        if current_time - last_print_time >= print_interval or not progress_queue.empty():
            print_progress()
            last_print_time = current_time

        try:
            result = result_queue.get(timeout=0.1)
            wid = result.get("worker_id", 0)
            wkey = (result["gpu_id"], wid)
            if "error" in result:
                print(f"\n❌ {result['error']}", flush=True)
                completed_workers.add(wkey)
            else:
                all_results[wkey] = result
                completed_workers.add(wkey)
                print(
                    f"\n   ✅ GPU {result['gpu_id']} worker{wid} 完成",
                    flush=True,
                )
        except Exception:
            pass
    
    # 最后打印一次所有GPU的最终进度
    print_progress()
    
    # 等待所有进程结束
    for p in processes:
        p.join()
        p.terminate()

    # 关闭 Manager 以避免资源泄漏警告
    manager.shutdown()

    print("\n✅ 所有GPU处理完成，正在合并结果...")
    
    # 合并所有GPU的结果
    per_image_candidates = {}
    all_relations_info = []
    total_missing_cot = 0
    total_pairs_checked = 0
    
    for wkey in sorted(all_results.keys()):
        result = all_results[wkey]
        if "error" in result:
            continue
        
        # 合并每张图片的候选
        for image_id, candidates in result['per_image_candidates'].items():
            per_image_candidates[image_id] = candidates
        
        # 合并关系信息
        all_relations_info.extend(result['all_relations_info'])
        
        # 累计统计信息
        total_missing_cot += result.get('missing_cot_count', 0)
        total_pairs_checked += result.get('total_pairs_checked', 0)
    
    # 重新分配关系索引（基于合并后的数据）
    print("   重新分配关系索引...")
    global_relation_idx = 0
    
    # 按图片ID排序处理，确保一致性
    for image_id in sorted(per_image_candidates.keys()):
        candidates = per_image_candidates[image_id]
        image_relation_idx = 0
        
        # 收集该图片的所有GT关系（去重，使用物体ID区分同名物体）
        gt_relations_set = set()
        gt_relations_list = []
        for cand in candidates:
            if cand['has_gt'] and cand['gt_predicate']:
                subject_id = cand.get('subject_id', None)
                object_id = cand.get('object_id', None)
                if subject_id is not None and object_id is not None:
                    key = (subject_id, object_id, cand['gt_predicate'])
                else:
                    key = (cand['subject'], cand['object'], cand['gt_predicate'])
                if key not in gt_relations_set:
                    gt_relations_set.add(key)
                    gt_relations_list.append({
                        'subject_id': subject_id,
                        'object_id': object_id,
                        'subject': cand['subject'],
                        'object': cand['object'],
                        'gt_predicate': cand['gt_predicate']
                    })
        
        # 为每个GT关系分配全局索引
        image_relation_idx_map = {}
        for rel_info in gt_relations_list:
            if rel_info['subject_id'] is not None and rel_info['object_id'] is not None:
                key = (rel_info['subject_id'], rel_info['object_id'], rel_info['gt_predicate'])
            else:
                key = (rel_info['subject'], rel_info['object'], rel_info['gt_predicate'])
            image_relation_idx_map[key] = global_relation_idx
            
            all_relations_info.append({
                'relation_idx': global_relation_idx,
                'image_id': image_id,
                'image_relation_idx': image_relation_idx,
                'subject_id': rel_info['subject_id'],
                'object_id': rel_info['object_id'],
                'subject': rel_info['subject'],
                'object': rel_info['object'],
                'gt_predicate': rel_info['gt_predicate']
            })
            global_relation_idx += 1
            image_relation_idx += 1
        
        # 更新候选中的关系索引
        for cand in candidates:
            if cand['has_gt'] and cand['gt_predicate']:
                subject_id = cand.get('subject_id', None)
                object_id = cand.get('object_id', None)
                if subject_id is not None and object_id is not None:
                    key = (subject_id, object_id, cand['gt_predicate'])
                else:
                    key = (cand['subject'], cand['object'], cand['gt_predicate'])
                if key in image_relation_idx_map:
                    rel_idx = image_relation_idx_map[key]
                    cand['relation_idx'] = rel_idx
                    cand['global_relation_idx'] = rel_idx
                else:
                    cand['relation_idx'] = -1
                    cand['global_relation_idx'] = -1
            else:
                cand['relation_idx'] = -1
                cand['global_relation_idx'] = -1
    
    # 输出统计信息
    print(f"\n✅ 预测完成！")
    print(f"   总图片数: {len(per_image_candidates)}")
    print(f"   总GT关系数: {len(all_relations_info)}")
    total_candidates = sum(len(candidates) for candidates in per_image_candidates.values())
    print(f"   总候选预测数: {total_candidates}")
    print(f"   检查的配对总数: {total_pairs_checked}")
    print(f"   缺失CoT描述的样本数: {total_missing_cot}")
    
    # 统计配对信息
    total_pairs = 0
    total_gt_pairs = 0
    for candidates in per_image_candidates.values():
        pairs_in_image = set((cand['subject'], cand['object']) for cand in candidates)
        gt_pairs_in_image = set((cand['subject'], cand['object']) for cand in candidates if cand['has_gt'])
        total_pairs += len(pairs_in_image)
        total_gt_pairs += len(gt_pairs_in_image)
    
    print(f"   总预测配对对数: {total_pairs}")
    print(f"   有GT的配对对数: {total_gt_pairs}")
    
    # 计算Per-Image Recall@50并取平均
    print("\n📊 计算Per-Image Recall@50（每张图片独立计算再平均）...")
    recall_results = calculate_average_recall_at_k(per_image_candidates, k=50)
    
    # 计算Mean Recall@50（针对每个谓词类别）
    print("\n📊 计算Mean Recall@50（针对所有谓词类别）...")
    mean_recall_results = calculate_mean_recall_per_predicate(per_image_candidates, PREDICATES, k=50)
    
    print("\n" + "="*80)
    print("评估结果 (Per-Image Recall@50)")
    print("="*80)
    print(f"平均 Recall@{recall_results['k']}: {recall_results['avg_recall@k']:.4f} ({recall_results['avg_recall@k']*100:.2f}%)")
    print(f"总图片数: {recall_results['total_images']}")
    print(f"总召回关系数: {recall_results['total_recalled_relations']}/{recall_results['total_gt_relations']}")
    
    # 计算平均配对统计
    if len(recall_results['per_image_results']) > 0:
        avg_total_pairs = sum(r.get('total_pairs', 0) for r in recall_results['per_image_results']) / len(recall_results['per_image_results'])
        avg_gt_pairs = sum(r.get('gt_pairs', 0) for r in recall_results['per_image_results']) / len(recall_results['per_image_results'])
    else:
        avg_total_pairs = 0
        avg_gt_pairs = 0
    
    print(f"平均每张图片预测配对对数: {avg_total_pairs:.1f}")
    print(f"平均每张图片有GT的配对对数: {avg_gt_pairs:.1f}")
    
    if recall_results['images_with_insufficient_candidates'] > 0:
        print(f"候选数不足{recall_results['k']}的图片: {recall_results['images_with_insufficient_candidates']}/{recall_results['total_images']}")
    print("="*80)
    
    print("\n" + "="*80)
    print("评估结果 (Mean Recall@50 - 所有谓词类别)")
    print("="*80)
    print(f"Mean Recall@{mean_recall_results['k']}: {mean_recall_results['mean_recall@k']:.4f} ({mean_recall_results['mean_recall@k']*100:.2f}%)")
    print(f"有效谓词类别数: {mean_recall_results['num_valid_predicates']}/{mean_recall_results['total_predicates']}")
    print("="*80)
    
    # 显示每个谓词的recall（前10个和后10个）
    print("\n谓词类别Recall详情（按recall排序）:")
    sorted_predicates = sorted(
        mean_recall_results['per_predicate_recall'].items(),
        key=lambda x: x[1]['recall'],
        reverse=True
    )
    
    # 只显示有GT的谓词
    predicates_with_gt = [(pred, stats) for pred, stats in sorted_predicates if stats['total'] > 0]
    
    if len(predicates_with_gt) > 0:
        print("\n  Top-10 表现最好的谓词:")
        for i, (pred, stats) in enumerate(predicates_with_gt[:10], 1):
            print(f"    {i:2d}. {pred:20s}: R={stats['recall']:.4f} ({stats['hit']:3d}/{stats['total']:3d})")
        
        if len(predicates_with_gt) > 10:
            print("\n  Bottom-10 表现最差的谓词:")
            for i, (pred, stats) in enumerate(predicates_with_gt[-10:], 1):
                print(f"    {i:2d}. {pred:20s}: R={stats['recall']:.4f} ({stats['hit']:3d}/{stats['total']:3d})")
    
    # 显示每张图片的recall分布
    per_image_recalls = [r['recall@k'] for r in recall_results['per_image_results']]
    if per_image_recalls:
        print(f"\nRecall分布统计:")
        print(f"  最大值: {max(per_image_recalls):.4f}")
        print(f"  最小值: {min(per_image_recalls):.4f}")
        print(f"  中位数: {sorted(per_image_recalls)[len(per_image_recalls)//2]:.4f}")
    
    per_image_top100_candidates: Dict[Any, List[Dict[str, Any]]] = {}
    total_top100_candidates = 0
    per_image_all_candidates: Dict[Any, List[Dict[str, Any]]] = {}
    total_all_candidates = 0

    if args.full_output:
        print("\n📦 正在整理每张图片的Top-100候选结果...")
        for image_id, candidates in per_image_candidates.items():
            sorted_candidates = sorted(candidates, key=lambda x: x['similarity'], reverse=True)
            top100 = sorted_candidates[: min(100, len(sorted_candidates))]
            per_image_top100_candidates[image_id] = top100
            total_top100_candidates += len(top100)
        print(f"   收集了 {len(per_image_top100_candidates)} 张图片的Top-100候选")
        print(f"   总候选数: {total_top100_candidates}")

        print("\n📦 正在整理每张图片的所有候选结果（完整：每 pair×50 谓词）...")
        for image_id, candidates in per_image_candidates.items():
            sorted_candidates = sorted(candidates, key=lambda x: x['similarity'], reverse=True)
            per_image_all_candidates[image_id] = sorted_candidates
            total_all_candidates += len(sorted_candidates)
        print(f"   收集了 {len(per_image_all_candidates)} 张图片的所有候选")
        print(f"   总候选数: {total_all_candidates}")
    else:
        print(
            "\n📦 轻量整理：每 pair 仅保留 similarity 最高谓词（排除 no relation，与 evaluate_stage3_ovsgg 一致）..."
        )
        for image_id, candidates in per_image_candidates.items():
            lite = collapse_to_pair_top1_minimal(candidates, exclude_no_relation=True)
            per_image_all_candidates[image_id] = lite
            total_all_candidates += len(lite)
        print(
            f"   共 {len(per_image_all_candidates)} 张图，写入 pair 级行数合计: {total_all_candidates}"
        )

    # 保存结果
    print(f"\n💾 正在保存结果到: {output_file}")
    summary_common: Dict[str, Any] = {
        'evaluation_method': 'stage3-with-cot',
        'framework': 'ms-swift',
        'save_format': 'full' if args.full_output else 'lite',
        'model_path': model_path,
        'adapter_path': adapter_path,
        'stage2_file': stage2_file,
        'use_original_query': args.use_original_query,
        'use_image': args.use_image,
        'predicate_templates_json': (
            None if args.no_predicate_templates_json else args.predicate_templates_json
        ),
        'predicate_infer_chunk_size': args.predicate_infer_chunk_size,
        'use_predicate_level_families': (
            False
            if args.no_predicate_templates_json
            else (not args.no_predicate_level_families)
        ),
        'query_segment': args.query_segment,
        'score_calibration': args.score_calibration,
        'query_fusion': args.query_fusion,
        'fusion_alpha': args.fusion_alpha if args.query_fusion == 'dual_ve_fs' else None,
        'so_prior_json': (args.so_prior_json or '').strip() or None,
        'so_prior_beta': float(args.so_prior_beta),
        'predicate_probe': 'multi_template_max_sim',
        'total_images': len(per_image_candidates),
        'total_gt_relations': len(all_relations_info),
        'total_candidates': total_candidates,
        'total_predicate_level_candidates': total_candidates,
        'total_rows_in_per_image_all': total_all_candidates,
        'avg_recall@50': recall_results['avg_recall@k'],
        'mean_recall@50': mean_recall_results['mean_recall@k'],
        'total_recalled_relations': recall_results['total_recalled_relations'],
        'num_valid_predicates': mean_recall_results['num_valid_predicates'],
        'images_with_insufficient_candidates': recall_results['images_with_insufficient_candidates'],
        'total_pairs': total_pairs,
        'total_gt_pairs': total_gt_pairs,
        'avg_pairs_per_image': total_pairs / len(per_image_candidates) if len(per_image_candidates) > 0 else 0,
        'avg_gt_pairs_per_image': total_gt_pairs / len(per_image_candidates) if len(per_image_candidates) > 0 else 0,
        'missing_cot_count': total_missing_cot,
        'total_pairs_checked': total_pairs_checked,
        'infer_batch_size': ibs,
        'max_batch_size': mbs,
        'num_workers_per_gpu': nwp,
    }
    if args.full_output:
        summary_common['total_top100_candidates'] = total_top100_candidates

    if args.full_output:
        output_data = {
            'summary': summary_common,
            'per_image_results': recall_results['per_image_results'],
            'mean_recall_per_predicate': mean_recall_results['per_predicate_recall'],
            'all_relations': all_relations_info,
            'per_image_top100_candidates': per_image_top100_candidates,
            'per_image_all_candidates': per_image_all_candidates,
        }
    else:
        output_data = {
            'summary': summary_common,
            'per_image_all_candidates': per_image_all_candidates,
        }
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print("✅ 结果已保存！")
    
    # 显示一些样例
    print("\n" + "="*80)
    print("Per-Image Recall样例（前5张图片）")
    print("="*80)
    for i, img_result in enumerate(recall_results['per_image_results'][:5], 1):
        print(f"\n{i}. 图片#{img_result['image_id']}")
        print(f"   Recall@50: {img_result['recall@k']:.4f} ({img_result['recall@k']*100:.2f}%)")
        print(f"   召回: {img_result['recalled_relations']}/{img_result['total_gt_relations']} 关系")
        print(f"   候选数: {img_result['total_candidates']}")


if __name__ == "__main__":
    # 设置multiprocessing启动方法为'spawn'
    try:
        import multiprocessing
        if multiprocessing.get_start_method(allow_none=True) != 'spawn':
            multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    
    main()
