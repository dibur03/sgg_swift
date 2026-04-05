#!/usr/bin/env python
"""
Stage3 Qwen3VLEmbedding 评测脚本（使用LoRA checkpoint）

使用方法：
    # 基本使用（自动使用所有GPU，不使用图像）
    python eval_stage3_qwen3vl_emb_lora.py
    
    # 使用图像
    python eval_stage3_qwen3vl_emb_lora.py --use_image
    
    # 指定GPU数量
    python eval_stage3_qwen3vl_emb_lora.py --num_gpus 4
    
    # 指定所有参数
    python eval_stage3_qwen3vl_emb_lora.py \
        --input_file /path/to/input.json \
        --stage2_file /path/to/stage2_output.json \
        --output_file /path/to/output.json \
        --model_path /path/to/Qwen3-VL-Embedding-2B \
        --lora_checkpoint /path/to/lora/checkpoint \
        --num_gpus 4 \
        --use_image \
        --image_dir /path/to/image/directory

    # 单卡多进程数据并行（每 GPU 上多份模型实例切分图片；显存约按实例数倍增）
    python eval_stage3_qwen3vl_emb_lora.py --num_workers_per_gpu 2
    
    # 使用自定义图像目录
    python eval_stage3_qwen3vl_emb_lora.py --use_image --image_dir /custom/path/to/images
    
    # 使用twoParagraph模式（只使用VISUAL_EVIDENCE和REASONING_THINKING）
    python eval_stage3_qwen3vl_emb_lora.py --cot_paragraph twoParagraph

默认 **轻量保存**：仅写入 per_image_all_candidates（每 pair 一条 argmax 谓词 + 精简 summary），
体积远小于完整输出；与 evaluate_stage3_ovsgg.py 的 pair-top1 口径一致。
若需 50 谓词×pair、all_relations、top100 等，请加 --full_output。
"""
import os
import sys
import json
import math
import argparse
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from multiprocessing import Process, Manager
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from peft import PeftModel

# Add the Qwen3-VL-Embedding-2B scripts to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Qwen3-VL-Embedding-2B', 'scripts'))

# Monkey-patch process_vision_info to handle unsupported parameters
_patched_func = None
try:
    from qwen_vl_utils.vision_process import process_vision_info as _original_process_vision_info
    import qwen_vl_utils.vision_process
    
    def _patched_process_vision_info(*args, **kwargs):
        kwargs.pop('image_patch_size', None)
        kwargs.pop('return_video_metadata', None)
        kwargs.pop('return_video_kwargs', None)
        result = _original_process_vision_info(*args, **kwargs)
        if isinstance(result, tuple):
            if len(result) == 2:
                images, video_inputs = result
                video_kwargs = {'do_sample_frames': False}
                return images, video_inputs, video_kwargs
            elif len(result) == 3:
                return result
            else:
                return result[0] if len(result) > 0 else None, result[1] if len(result) > 1 else None, {'do_sample_frames': False}
        else:
            return result, None, {'do_sample_frames': False}
    
    qwen_vl_utils.vision_process.process_vision_info = _patched_process_vision_info
    _patched_func = _patched_process_vision_info
except ImportError:
    pass

import qwen3_vl_embedding
if _patched_func is not None:
    qwen3_vl_embedding.process_vision_info = _patched_func

from qwen3_vl_embedding import Qwen3VLEmbedder

# Model wrapper with LoRA checkpoint loading
class Qwen3VLEmbeddingModelWithLoRA(nn.Module):
    """
    Wrapper model that uses Qwen3-VL-Embedding encoder with LoRA checkpoint.
    """
    
    def __init__(
        self,
        model_path: str,
        lora_checkpoint: str,
        use_image: bool = True,
        gpu_id: Optional[int] = None,
        pooling_type: str = 'mean'
    ):
        super().__init__()
        self.use_image = use_image
        self.pooling_type = pooling_type.lower()
        if self.pooling_type not in ('mean', 'last'):
            raise ValueError(f"pooling_type must be 'mean' or 'last', got: {pooling_type}")
        
        # GPU identifier for multi-GPU environments
        gpu_prefix = f"[GPU{gpu_id}] " if gpu_id is not None else ""
        
        # Load Qwen3-VL-Embedding model
        self.embedder = Qwen3VLEmbedder(
            model_name_or_path=model_path,
            max_length=8192,
            **{}
        )
        
        # Load LoRA checkpoint
        print(f"{gpu_prefix}📂 Loading LoRA checkpoint from: {lora_checkpoint}")
        if not os.path.exists(lora_checkpoint):
            raise ValueError(f"LoRA checkpoint not found: {lora_checkpoint}")
        
        # Check if adapter_config.json exists
        adapter_config_path = os.path.join(lora_checkpoint, "adapter_config.json")
        if not os.path.exists(adapter_config_path):
            raise ValueError(f"adapter_config.json not found in checkpoint: {lora_checkpoint}")
        
        # Load LoRA adapter using PeftModel
        self.embedder.model = PeftModel.from_pretrained(
            self.embedder.model,
            lora_checkpoint,
            is_trainable=False
        )
        
        # Set model to eval mode
        self.embedder.model.eval()
        
        # Freeze all parameters (including LoRA)
        for param in self.embedder.model.parameters():
            param.requires_grad = False
        
        # Print LoRA parameters info
        print(f"{gpu_prefix}✅ LoRA checkpoint loaded successfully")
        print(f"\n{gpu_prefix}" + "="*60)
        print(f"{gpu_prefix}📊 LoRA Parameters Statistics:")
        print(f"{gpu_prefix}" + "="*60)
        
        # Use PEFT's print_trainable_parameters if available
        if isinstance(self.embedder.model, PeftModel):
            try:
                print(f"{gpu_prefix}📊 Trainable Parameters (from PEFT):")
                self.embedder.model.print_trainable_parameters()
            except Exception as e:
                print(f"{gpu_prefix}⚠️  Warning: Failed to use PEFT's print_trainable_parameters: {e}")
        
        # Manual calculation of LoRA parameters
        peft_model = self.embedder.model
        if isinstance(peft_model, PeftModel):
            # Get all parameters
            total_params = sum(p.numel() for p in peft_model.parameters())
            
            # Get LoRA parameters (parameters that contain 'lora' in their name)
            lora_params = {}
            lora_param_count = 0
            for name, param in peft_model.named_parameters():
                if 'lora' in name.lower():
                    lora_params[name] = param
                    lora_param_count += param.numel()
            
            # Get base model parameters
            base_model = peft_model.get_base_model()
            base_params = sum(p.numel() for p in base_model.parameters())
            
            print(f"\n{gpu_prefix}📊 LoRA Parameters (Manual Calculation):")
            print(f"{gpu_prefix}  Base model parameters: {base_params:,}")
            print(f"{gpu_prefix}  LoRA parameters: {lora_param_count:,}")
            print(f"{gpu_prefix}  Total parameters (base + LoRA): {total_params:,}")
            if base_params > 0:
                print(f"{gpu_prefix}  LoRA ratio: {100 * lora_param_count / base_params:.4f}%")
            
            # Print LoRA parameter details (only show summary for multi-GPU to avoid clutter)
            if lora_param_count > 0:
                if gpu_id is None or gpu_id == 0:
                    # Show full details only for single GPU or GPU 0
                    print(f"\n{gpu_prefix}📋 LoRA Parameter Details:")
                    # Group by module
                    lora_modules = {}
                    for name, param in lora_params.items():
                        # Extract module path (e.g., "model.layers.0.self_attn.q_proj.lora_A")
                        parts = name.split('.')
                        # Find the layer/module name before 'lora_A' or 'lora_B'
                        module_key = None
                        for i, part in enumerate(parts):
                            if part in ['lora_A', 'lora_B', 'lora_embedding_A', 'lora_embedding_B']:
                                module_key = '.'.join(parts[:i])
                                break
                        if module_key is None:
                            module_key = '.'.join(parts[:-1]) if len(parts) > 1 else name
                        
                        if module_key not in lora_modules:
                            lora_modules[module_key] = []
                        lora_modules[module_key].append((name, param))
                    
                    for module_name, param_list in sorted(lora_modules.items()):
                        param_count = sum(p.numel() for _, p in param_list)
                        print(f"{gpu_prefix}  {module_name}: {param_count:,} parameters")
                        if len(param_list) <= 5:
                            for pname, p in param_list:
                                print(f"{gpu_prefix}    - {pname}: {p.shape} ({p.numel():,} params)")
                        else:
                            print(f"{gpu_prefix}    ... ({len(param_list)} parameter groups)")
                            for pname, p in param_list[:3]:
                                print(f"{gpu_prefix}    - {pname}: {p.shape} ({p.numel():,} params)")
                            print(f"{gpu_prefix}    ... (and {len(param_list) - 3} more)")
                else:
                    # For other GPUs, just show summary
                    print(f"\n{gpu_prefix}📋 LoRA Parameter Summary: {len(lora_params)} LoRA parameter groups loaded")
        else:
            print(f"{gpu_prefix}⚠️  Warning: Model is not a PeftModel, cannot extract LoRA parameters")
        
        print(f"{gpu_prefix}" + "="*60 + "\n")
    
    @staticmethod
    def _pooling_mean(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Mean pooling over all non-padding tokens.
        
        Args:
            hidden_state: [batch_size, seq_len, hidden_dim]
            attention_mask: [batch_size, seq_len]
            
        Returns:
            [batch_size, hidden_dim]
        """
        # Mask out padding tokens
        masked_hidden = hidden_state * attention_mask.unsqueeze(-1).float()
        # Sum over sequence length
        sum_hidden = masked_hidden.sum(dim=1)  # [batch_size, hidden_dim]
        # Divide by number of non-padding tokens
        sum_mask = attention_mask.sum(dim=1, keepdim=True).float()  # [batch_size, 1]
        # Avoid division by zero
        sum_mask = torch.clamp(sum_mask, min=1e-9)
        return sum_hidden / sum_mask

    @staticmethod
    def _pooling_last_token(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Last token pooling: take the hidden state at the last non-padding position.
        
        Args:
            hidden_state: [batch_size, seq_len, hidden_dim]
            attention_mask: [batch_size, seq_len]
            
        Returns:
            [batch_size, hidden_dim]
        """
        # Last valid index per sequence: (cumsum - 1), clamp to 0 for empty
        seq_lengths = attention_mask.sum(dim=1)  # [batch_size]
        last_indices = (seq_lengths - 1).clamp(min=0).long()  # [batch_size]
        # Gather: hidden_state[b, last_indices[b], :] for each b
        batch_size = hidden_state.size(0)
        last_hidden = hidden_state[
            torch.arange(batch_size, device=hidden_state.device),
            last_indices,
            :
        ]  # [batch_size, hidden_dim]
        return last_hidden
    
    def encode_text(self, texts: List[str], images: Optional[List[Optional[str]]] = None) -> torch.Tensor:
        """
        Encode texts (and optionally images) using Qwen3-VL-Embedding model with LoRA.
        
        Args:
            texts: List of text strings
            images: Optional list of image paths (or None for each item)
            
        Returns:
            Embeddings tensor [batch_size, embedding_dim]
        """
        if not texts or len(texts) == 0:
            raise ValueError("encode_text received empty texts list")
        
        batch_inputs = []
        for i, text in enumerate(texts):
            if text and text.strip():
                text_value = text
            else:
                text_value = "NULL"
            image_path = images[i] if images is not None else None
            if self.use_image and image_path and os.path.exists(image_path):
                batch_inputs.append({
                    'text': text_value,
                    'image': image_path
                })
            else:
                batch_inputs.append({
                    'text': text_value,
                    'image': None
                })
        
        self.embedder.model.eval()
        
        conversations = []
        for ele in batch_inputs:
            conv = self.embedder.format_model_input(
                text=ele.get('text'),
                image=ele.get('image'),
                video=ele.get('video'),
                instruction=ele.get('instruction'),
                fps=ele.get('fps'),
                max_frames=ele.get('max_frames')
            )
            if not conv or len(conv) == 0:
                raise ValueError(f"format_model_input returned empty conversation for input: {ele}")
            if not isinstance(conv, list) or len(conv) < 2:
                raise ValueError(f"format_model_input returned invalid conversation format: {conv}")
            conversations.append(conv)
        
        if not conversations or len(conversations) == 0:
            raise ValueError("format_model_input returned empty conversations list")
        
        processed_inputs = self.embedder._preprocess_inputs(conversations)
        processed_inputs = {k: v.to(self.embedder.model.device) for k, v in processed_inputs.items()}
        
        with torch.no_grad():
            outputs = self.embedder.model(**processed_inputs)
            mask = processed_inputs.get('attention_mask')
            if self.pooling_type == 'last':
                embeddings = self._pooling_last_token(outputs.last_hidden_state, mask)
            else:
                embeddings = self._pooling_mean(outputs.last_hidden_state, mask)
        
        return embeddings


# 50个谓词列表（与 predict_scene_graph_recall_stage3.py 一致）
PREDICATES = [
    "above", "across", "against", "along", "and", "at", "attached to", "behind",
    "belonging to", "between", "carrying", "covered in", "covering", "eating",
    "flying in", "for", "from", "growing on", "hanging from", "has", "holding",
    "in", "in front of", "laying on", "looking at", "lying on", "made of",
    "mounted on", "near", "of", "on", "on back of", "over", "painted on",
    "parked on", "part of", "playing", "riding", "says", "sitting on",
    "standing on", "to", "under", "using", "walking in", "walking on",
    "watching", "wearing", "wears", "with",
]

_OV_SGG_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PREDICATE_TEMPLATES_JSON = os.path.join(_OV_SGG_SCRIPT_DIR, "predicate_probe_templates.json")


def format_bbox_as_special_token(bbox, normalize=True, original_width=1024, original_height=1024):
    """将边界框转换为 Qwen2-VL/Qwen3-VL 的 special token 格式（与三阶段脚本一致）。"""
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


def load_predicate_template_lists(
    json_path: str,
    predicates: List[str],
    use_predicate_level_families: bool = True,
) -> List[List[str]]:
    """外置多模板 + 可选 relation_families / family_templates（与 predict_scene_graph_recall_stage3.py 一致）。"""
    default_single = ["The subject is {predicate} the object"]
    if not json_path or not os.path.isfile(json_path):
        return [[t.format(predicate=p) for t in default_single] for p in predicates]
    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    defaults = cfg.get("default_templates") or default_single
    per = cfg.get("templates") or {}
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


# 默认路径（与 predict_scene_graph_recall_stage3.py 对齐，可按需改）
STAGE2_OUTPUT_FILE = "/public/home/xiaojw2025/Data/stage2/qwen3_vl_4b/qwen3emb_5000_alltop1_v2.json"
INPUT_FILE = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_5000_images.json"
OUTPUT_FILE = "/public/home/xiaojw2025/Data/stage3/qwen3vl_emb_lora_stage3_supervised.json"
MODEL_PATH = "/public/home/xiaojw2025/.cache/modelscope/hub/models/Qwen/Qwen3-VL-Embedding-2B"
LORA_CHECKPOINT = "/public/home/xiaojw2025/Workspace/VLM2Vec/models/supervised_qwen34b_last_0402/best_model_eval"


def extract_two_paragraphs(cot_description):
    """
    从CoT描述中提取VISUAL_EVIDENCE和REASONING_THINKING两个段落
    
    Args:
        cot_description: 完整的CoT描述文本
        
    Returns:
        tuple: (extracted_text, is_valid)
            - extracted_text: 提取的两个段落文本（如果有效）
            - is_valid: 是否成功提取了两个必需的段落
    """
    if not cot_description or not cot_description.strip():
        return None, False
    
    visual_evidence_pattern = r'<VISUAL_EVIDENCE>(.*?)</VISUAL_EVIDENCE>'
    reasoning_thinking_pattern = r'<REASONING_THINKING>(.*?)</REASONING_THINKING>'
    
    visual_evidence_match = re.search(visual_evidence_pattern, cot_description, re.DOTALL | re.IGNORECASE)
    reasoning_thinking_match = re.search(reasoning_thinking_pattern, cot_description, re.DOTALL | re.IGNORECASE)
    
    # 检查两个段落是否都存在
    if not visual_evidence_match or not reasoning_thinking_match:
        return None, False
    
    visual_evidence_text = visual_evidence_match.group(1).strip()
    reasoning_thinking_text = reasoning_thinking_match.group(1).strip()
    
    # 检查提取的内容是否为空
    if not visual_evidence_text or not reasoning_thinking_text:
        return None, False
    
    # 组合两个段落
    extracted_text = f"<VISUAL_EVIDENCE>{visual_evidence_text}</VISUAL_EVIDENCE>\n<REASONING_THINKING>{reasoning_thinking_text}</REASONING_THINKING>"
    
    return extracted_text, True


def load_stage2_cot_data(stage2_file, cot_paragraph='full'):
    """
    加载stage2的输出文件，建立(image_id, subject_id, object_id) -> CoT描述的映射

    Args:
        stage2_file: Stage2输出文件路径
        cot_paragraph:
            - 'full': 与三阶段脚本一致，使用完整 stage2_generated_description
            - 'twoParagraph': 仅 VISUAL_EVIDENCE + REASONING_THINKING（带标签）
            - 'segments': 按三阶段 extract_cot_segments 抽 3 段后拼成带标签文本
    """
    print(f"📖 正在加载Stage2 CoT数据: {stage2_file}")
    print(f"   CoT段落模式: {cot_paragraph}")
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
    skipped_empty_cot = 0
    skipped_missing_segments = 0
    
    for result in results:
        image_id = result['image_id']
        subject_id = result.get('subject_id', None)
        object_id = result.get('object_id', None)
        subject = result['subject'].strip()
        object_name = result['object'].strip()
        cot_description = result.get('stage2_generated_description', '').strip()
        
        if not cot_description:
            skipped_empty_cot += 1
            continue
        
        # 根据cot_paragraph参数处理CoT描述
        if cot_paragraph == 'twoParagraph':
            extracted_text, is_valid = extract_two_paragraphs(cot_description)
            if not is_valid:
                skipped_missing_segments += 1
                continue
            cot_description = extracted_text
        elif cot_paragraph == 'segments':
            segs = extract_cot_segments(cot_description, quiet=True)
            cot_description = (
                f"<VISUAL_EVIDENCE>{segs[0]}</VISUAL_EVIDENCE>\n"
                f"<REASONING_THINKING>{segs[1]}</REASONING_THINKING>\n"
                f"<FINAL_SUMMARY>{segs[2]}</FINAL_SUMMARY>"
            )

        if subject_id is not None and object_id is not None:
            key_formats = [
                (str(image_id), subject_id, object_id),
                (image_id, subject_id, object_id),
            ]
            if isinstance(image_id, str) and image_id.isdigit():
                key_formats.append((int(image_id), subject_id, object_id))
            
            for key_format in key_formats:
                cot_map[key_format] = cot_description
        else:
            key_formats = [
                (str(image_id), subject, object_name),
                (image_id, subject, object_name),
            ]
            if isinstance(image_id, str) and image_id.isdigit():
                key_formats.append((int(image_id), subject, object_name))
            
            for key_format in key_formats:
                cot_map[key_format] = cot_description
    
    unique_entries = len(results)
    valid_entries = unique_entries - skipped_empty_cot - skipped_missing_segments
    total_keys = len(cot_map)
    print(f"   ✓ 加载了 {valid_entries} 个有效CoT描述（共 {total_keys} 个key格式）")
    if skipped_empty_cot > 0:
        print(f"   ⚠️  跳过了 {skipped_empty_cot} 个空CoT描述")
    if skipped_missing_segments > 0:
        print(f"   ⚠️  跳过了 {skipped_missing_segments} 个缺少必需段落的CoT描述（twoParagraph 模式）")
    return cot_map


def extract_cot_segments(generated_text, quiet: bool = False):
    """
    从生成的 CoT 文本中提取 3 个段落（与 predict_scene_graph_recall_stage3.py 一致）：
    [VISUAL_EVIDENCE, REASONING_THINKING, FINAL_SUMMARY]
    """
    segments = []

    patterns = [
        r'<VISUAL_EVIDENCE>(.*?)</VISUAL_EVIDENCE>',
        r'<REASONING_THINKING>(.*?)</REASONING_THINKING>',
    ]

    segment_names = ["VISUAL_EVIDENCE", "REASONING_THINKING"]
    for idx, pattern in enumerate(patterns):
        match = re.search(pattern, generated_text, re.DOTALL | re.IGNORECASE)
        if match:
            segment_text = match.group(1).strip()
            if segment_text:
                segments.append(segment_text)
            else:
                if not quiet:
                    print(f"⚠️  警告: CoT段落 {segment_names[idx]} 为空，使用[EMPTY]占位符")
                segments.append("[EMPTY]")
        else:
            if not quiet:
                print(f"⚠️  警告: CoT段落 {segment_names[idx]} 缺失，使用[MISSING]占位符")
            segments.append("[MISSING]")

    final_pattern_with_close = r'<FINAL_SUMMARY>(.*?)</FINAL_SUMMARY>'
    final_pattern_without_close = r'<FINAL_SUMMARY>(.*?)$'

    match = re.search(final_pattern_with_close, generated_text, re.DOTALL | re.IGNORECASE)
    if match:
        segment_text = match.group(1).strip()
        if segment_text:
            segments.append(segment_text)
        else:
            if not quiet:
                print("⚠️  警告: CoT段落 FINAL_SUMMARY 为空，使用[EMPTY]占位符")
            segments.append("[EMPTY]")
    else:
        match = re.search(final_pattern_without_close, generated_text, re.DOTALL | re.IGNORECASE)
        if match:
            segment_text = match.group(1).strip()
            if segment_text:
                segments.append(segment_text)
            else:
                segments.append("[EMPTY]")
        else:
            if not quiet:
                print("⚠️  警告: CoT段落 FINAL_SUMMARY 完全缺失，使用[MISSING]占位符")
            segments.append("[MISSING]")

    return segments


def compute_similarity(query_emb, predicate_emb):
    """
    计算两个embedding的余弦相似度
    注意：query_emb和predicate_emb都是原始embedding，都需要归一化
    """
    # query_emb: [1, embedding_dim] or [embedding_dim]
    # predicate_emb: [1, embedding_dim] or [embedding_dim]
    
    if query_emb.dim() == 1:
        query_emb = query_emb.unsqueeze(0)
    if predicate_emb.dim() == 1:
        predicate_emb = predicate_emb.unsqueeze(0)
    
    # 归一化两个embedding
    query_emb_normalized = F.normalize(query_emb, p=2, dim=-1)
    predicate_emb_normalized = F.normalize(predicate_emb, p=2, dim=-1)
    
    # 计算余弦相似度（点积，因为都已归一化）
    similarity = torch.sum(query_emb_normalized * predicate_emb_normalized, dim=-1)
    return similarity.item()


def resolve_image_path(image_path, image_dir=None):
    """
    解析图像路径：如果是绝对路径则直接使用，否则拼接image_dir
    
    Args:
        image_path: 图像路径（可能是绝对路径、相对路径或文件名）
        image_dir: 图像目录（默认None）
    
    Returns:
        解析后的完整图像路径
    """
    if not image_path:
        return None
    
    # 如果是绝对路径，直接使用
    if os.path.isabs(image_path):
        return image_path
    
    # 如果提供了image_dir，拼接路径
    if image_dir:
        return os.path.join(image_dir, image_path)
    
    # 否则返回原路径
    return image_path


def _norm_id_collapse(v: Any) -> Any:
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.isdigit():
        return int(v)
    return v


def _pair_key_collapse(c: Dict[str, Any]) -> Tuple[Any, Any, Any]:
    sid = _norm_id_collapse(c.get("subject_id"))
    oid = _norm_id_collapse(c.get("object_id"))
    if sid is not None and oid is not None:
        return ("id", sid, oid)
    return ("name", str(c.get("subject", "")), str(c.get("object", "")))


def collapse_to_pair_top1_minimal(
    candidates: List[Dict[str, Any]],
    exclude_no_relation: bool = True,
) -> List[Dict[str, Any]]:
    """
    与 evaluate_stage3_ovsgg.collapse_per_pair_top1 规则一致，但每条只保留 OV-SGG 所需字段：
    subject_id, object_id, subject, object, predicted_predicate, similarity。
    """
    groups: Dict[Tuple[Any, Any, Any], List[Dict[str, Any]]] = {}
    for c in candidates:
        groups.setdefault(_pair_key_collapse(c), []).append(c)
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


def predict_relation(
    model,
    image_path,
    subject_obj,
    object_obj,
    original_width,
    original_height,
    cot_description,
    predicate_vectors=None,
    device='cuda',
    use_original_query=False,
    use_image=False,
    image_dir=None,
):
    """
    预测关系，使用 stage2 的 CoT 描述；谓词侧与三阶段脚本一致（多模板 max 相似度或 [P,D]）。
    """
    if not cot_description or not cot_description.strip():
        return None

    query_text = cot_description.strip()

    if use_original_query:
        subj_ref = format_object_with_ref(subject_obj['class_name'])
        obj_ref = format_object_with_ref(object_obj['class_name'])
        subj_bbox_token = format_bbox_as_special_token(
            subject_obj['bbox'],
            normalize=True,
            original_width=original_width,
            original_height=original_height,
        )
        obj_bbox_token = format_bbox_as_special_token(
            object_obj['bbox'],
            normalize=True,
            original_width=original_width,
            original_height=original_height,
        )
        coordinate_prefix = (
            f"In the given image, the subject {subj_ref} is located at {subj_bbox_token},"
            f"the object{obj_ref} is located at {obj_bbox_token}. "
            f"Please describe the predicate relationship between the subject and the object "
            f"as the subject is *predicate* the object.Besides,"
        )
        query_text = f"{coordinate_prefix}{query_text}"

    query_image = None
    if use_image:
        try:
            resolved_image_path = resolve_image_path(image_path, image_dir)
            query_image = resolved_image_path if resolved_image_path and os.path.exists(resolved_image_path) else None
        except Exception as e:
            print(f"⚠️  错误: 无法解析图像路径 {image_path}: {str(e)}")
            query_image = None

    query_images = [query_image] if query_image else [None]
    with torch.no_grad():
        query_embeddings = model.encode_text([query_text], query_images)

    predicate_scores = []

    if predicate_vectors is not None:
        with torch.no_grad():
            if isinstance(predicate_vectors, dict) and 'emb' in predicate_vectors:
                emb = predicate_vectors['emb']
                mask = predicate_vectors['mask']
                if not torch.is_tensor(emb):
                    emb = torch.as_tensor(emb)
                if not torch.is_tensor(mask):
                    mask = torch.as_tensor(mask)
                emb = emb.to(device=device, dtype=query_embeddings.dtype)
                mask = mask.to(device=device, dtype=query_embeddings.dtype)
                q = query_embeddings
                if q.dim() > 1:
                    q = q.reshape(-1)
                q = F.normalize(q, p=2, dim=-1)
                emb = F.normalize(emb, p=2, dim=-1)
                dots = torch.einsum('ptd,d->pt', emb, q)
                dots = dots.masked_fill(mask < 0.5, float('-inf'))
                best_sim, _ = dots.max(dim=-1)
                for i, predicate in enumerate(PREDICATES):
                    predicate_scores.append({'predicate': predicate, 'similarity': best_sim[i].item()})
            else:
                pv = predicate_vectors
                if not torch.is_tensor(pv):
                    pv = torch.as_tensor(pv)
                pv = pv.to(device=device, dtype=query_embeddings.dtype)
                for i, predicate in enumerate(PREDICATES):
                    pred_vec = pv[i : i + 1]
                    similarity = compute_similarity(query_embeddings, pred_vec)
                    predicate_scores.append({'predicate': predicate, 'similarity': similarity})
    else:
        for predicate in PREDICATES:
            predicate_text = f'The subject is {predicate} the object'
            pred_embeddings = model.encode_text([predicate_text], [None])
            similarity = compute_similarity(query_embeddings, pred_embeddings)
            predicate_scores.append({'predicate': predicate, 'similarity': similarity})

    return predicate_scores


def precompute_predicate_vectors(
    model,
    predicates,
    device='cuda',
    progress_queue=None,
    gpu_id=None,
    templates_json_path: Optional[str] = None,
    infer_chunk_size: int = 128,
    use_predicate_level_families: bool = True,
):
    """
    预计算谓词探针向量（与三阶段脚本语义一致）：多模板 pack 为 emb [P,T,D] + mask，encode_text 分块防 OOM。
    """
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f'GPU{gpu_id}: 开始预计算谓词向量...'))

    use_file = bool(templates_json_path) and os.path.isfile(templates_json_path)
    template_lists = load_predicate_template_lists(
        templates_json_path if use_file else '',
        predicates,
        use_predicate_level_families=use_predicate_level_families,
    )

    if use_file:
        if progress_queue is not None and gpu_id is not None:
            n_lines = sum(len(t) for t in template_lists)
            lvl = '含 level families' if use_predicate_level_families else '不含 level families'
            progress_queue.put(
                (gpu_id, f'GPU{gpu_id}: 多模板模式（{lvl}），{len(predicates)} 谓词 / {n_lines} 条探针句')
            )
    else:
        if progress_queue is not None and gpu_id is not None:
            progress_queue.put((gpu_id, f'GPU{gpu_id}: 单模板模式（JSON 未指定或不存在）'))

    all_texts: List[str] = []
    index_map: List[Tuple[int, int]] = []
    for pi, texts in enumerate(template_lists):
        for ti, predicate_text in enumerate(texts):
            all_texts.append(predicate_text)
            index_map.append((pi, ti))

    rows: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(all_texts), infer_chunk_size):
            chunk_texts = all_texts[start : start + infer_chunk_size]
            chunk_imgs = [None] * len(chunk_texts)
            emb_chunk = model.encode_text(chunk_texts, chunk_imgs)
            rows.append(emb_chunk.detach().float().cpu())

    full = torch.cat(rows, dim=0) if rows else torch.zeros(0, 0)
    num_p = len(predicates)
    counts = [len(t) for t in template_lists]
    t_max = max(counts) if counts else 1
    dim = int(full.shape[1]) if full.numel() > 0 else 0
    emb = torch.zeros(num_p, t_max, dim, dtype=torch.float32)
    mask = torch.zeros(num_p, t_max, dtype=torch.float32)

    for row_idx, (pi, ti) in enumerate(index_map):
        emb[pi, ti] = full[row_idx]
        mask[pi, ti] = 1.0

    pack = {
        'mode': 'multi_template' if (use_file or (counts and max(counts) > 1)) else 'single_template',
        'emb': emb,
        'mask': mask,
        'templates_json_path': os.path.abspath(templates_json_path) if use_file else None,
        'num_templates_per_predicate': counts,
        'use_predicate_level_families': bool(use_predicate_level_families),
    }

    if progress_queue is not None and gpu_id is not None:
        progress_queue.put(
            (gpu_id, f'GPU{gpu_id}: 谓词向量预计算完成, emb shape: {tuple(emb.shape)}, T_max={t_max}')
        )

    return pack


def calculate_recall_at_k_per_image(image_candidate_predictions, k=50):
    """
    计算单张图片的recall@k
    """
    gt_relations = set()
    for pred in image_candidate_predictions:
        if pred['has_gt'] and pred['relation_idx'] >= 0:
            gt_relations.add(pred['relation_idx'])
    
    # 过滤掉no relation的预测
    non_bg_candidates = []
    for pred in image_candidate_predictions:
        if pred.get('predicted_predicate') != 'no relation':
            non_bg_candidates.append(pred)
    
    # 按相似度排序，取top-k
    predictions_sorted = sorted(non_bg_candidates, key=lambda x: x['similarity'], reverse=True)
    actual_k = min(k, len(predictions_sorted))
    top_k_predictions = predictions_sorted[:actual_k]
    
    # 统计召回的关系
    recalled_relations = set()
    for pred in top_k_predictions:
        if pred['relation_idx'] in gt_relations and pred['is_correct']:
            recalled_relations.add(pred['relation_idx'])
    
    total_gt_relations = len(gt_relations)
    recall = len(recalled_relations) / total_gt_relations if total_gt_relations > 0 else 0.0
    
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
    """
    计算每个谓词类别的mean recall@50
    """
    predicate_stats = {pred: {'hit': 0, 'total': 0} for pred in predicates}
    
    for image_id, candidates in per_image_candidates.items():
        gt_relations = set()
        for cand in candidates:
            if cand['relation_idx'] >= 0:
                gt_relations.add(cand['relation_idx'])
        
        non_bg_candidates = []
        for cand in candidates:
            if cand.get('predicted_predicate') != 'no relation':
                non_bg_candidates.append(cand)
        
        predictions_sorted = sorted(non_bg_candidates, key=lambda x: x['similarity'], reverse=True)
        actual_k = min(k, len(predictions_sorted))
        top_k_predictions = predictions_sorted[:actual_k]
        
        gt_predicates_in_image = {}
        recalled_predicates_in_image = {}
        
        for cand in candidates:
            if not cand['has_gt'] or cand['relation_idx'] == -1:
                continue
            gt_pred = cand['gt_predicate']
            relation_idx = cand['relation_idx']
            if relation_idx not in gt_predicates_in_image:
                gt_predicates_in_image[relation_idx] = gt_pred
                predicate_stats[gt_pred]['total'] += 1
        
        for cand in top_k_predictions:
            if cand['relation_idx'] in gt_relations and cand['is_correct']:
                relation_idx = cand['relation_idx']
                gt_pred = cand['gt_predicate']
                if relation_idx not in recalled_predicates_in_image:
                    recalled_predicates_in_image[relation_idx] = gt_pred
                    predicate_stats[gt_pred]['hit'] += 1
    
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
    
    mean_recall = sum(valid_predicates) / len(valid_predicates) if valid_predicates else 0.0
    
    return {
        'mean_recall@k': mean_recall,
        'k': k,
        'per_predicate_recall': per_predicate_recall,
        'num_valid_predicates': len(valid_predicates),
        'total_predicates': len(predicates)
    }


def calculate_average_recall_at_k(per_image_candidates, k=50):
    """
    计算平均recall@k
    """
    per_image_results = []
    total_recall = 0.0
    valid_images = 0
    
    for image_id, candidates in per_image_candidates.items():
        img_result = calculate_recall_at_k_per_image(candidates, k)
        img_result['image_id'] = image_id
        per_image_results.append(img_result)
        total_recall += img_result['recall@k']
        valid_images += 1
    
    avg_recall = total_recall / valid_images if valid_images > 0 else 0.0
    
    total_gt_relations = sum(r['total_gt_relations'] for r in per_image_results)
    total_recalled_relations = sum(r['recalled_relations'] for r in per_image_results)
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


def process_data_shard(
    gpu_id,
    worker_id,
    data_shard,
    model_path,
    lora_checkpoint,
    predicate_vectors_dict,
    gpu_predicate_locks,
    cot_map,
    result_queue,
    progress_queue,
    use_original_query=False,
    use_image=False,
    image_dir=None,
    pooling_type='mean',
    predicate_templates_json: Optional[str] = None,
    predicate_infer_chunk_size: int = 128,
    use_predicate_level_families: bool = True,
):
    """
    在指定 GPU 上由 worker_id 进程处理 data_shard。

    同一 GPU 上多 worker 时各自加载完整模型；谓词向量仅预计算一次，经 gpu_predicate_locks[gpu_id]
    串行化写入 predicate_vectors_dict[gpu_id] 供同卡其它 worker 读取。
    """
    worker_tag = f"{gpu_id}:{worker_id}"
    device = f'cuda:{gpu_id}'
    torch.cuda.set_device(gpu_id)
    
    try:
        # 加载模型
        progress_queue.put((worker_tag, f"GPU{gpu_id} worker{worker_id}: 开始加载模型..."))
        
        model = Qwen3VLEmbeddingModelWithLoRA(
            model_path=model_path,
            lora_checkpoint=lora_checkpoint,
            use_image=use_image,
            gpu_id=gpu_id,
            pooling_type=pooling_type
        )
        
        model = model.to(device)
        model.eval()
        
        progress_queue.put((worker_tag, f"GPU{gpu_id} worker{worker_id}: ✅ 模型加载完成"))
        
        with gpu_predicate_locks[gpu_id]:
            if gpu_id not in predicate_vectors_dict:
                predicate_vectors = precompute_predicate_vectors(
                    model,
                    PREDICATES,
                    device=device,
                    progress_queue=progress_queue,
                    gpu_id=gpu_id,
                    templates_json_path=predicate_templates_json,
                    infer_chunk_size=predicate_infer_chunk_size,
                    use_predicate_level_families=use_predicate_level_families,
                )
                predicate_vectors_dict[gpu_id] = {
                    k: (v.cpu() if torch.is_tensor(v) else v) for k, v in predicate_vectors.items()
                }
            else:
                predicate_vectors = predicate_vectors_dict[gpu_id]
                progress_queue.put(
                    (worker_tag, f"GPU{gpu_id} worker{worker_id}: 使用本卡已预计算的谓词向量")
                )
        
        # 处理该GPU的数据分片
        per_image_candidates = {}
        all_relations_info = []
        processed_images = 0
        total_images = len(data_shard)
        missing_cot_count = 0
        total_pairs_checked = 0
        
        progress_queue.put((worker_tag, f"GPU{gpu_id} worker{worker_id}: 开始处理 {total_images} 张图片"))
        
        for img_idx, img_data in enumerate(data_shard):
            image_id = img_data['image_id']
            image_path = img_data['image_path']
            objects = img_data['objects']
            relations = img_data['relations']
            
            resolved_image_path = resolve_image_path(image_path, image_dir)
            original_width, original_height = 1024, 1024

            if use_image:
                if not resolved_image_path or not os.path.exists(resolved_image_path):
                    error_msg = (
                        f"⚠️  错误: 图像不存在，跳过该图片 (image_id: {image_id}, image_path: {resolved_image_path})"
                    )
                    progress_queue.put((worker_tag, f"GPU{gpu_id} w{worker_id}: {error_msg}"))
                    continue
                try:
                    with Image.open(resolved_image_path) as img:
                        original_width, original_height = img.size
                except Exception as e:
                    error_msg = f"⚠️  错误: 无法打开图像，跳过该图片 (image_id: {image_id}, error: {str(e)})"
                    progress_queue.put((worker_tag, f"GPU{gpu_id} w{worker_id}: {error_msg}"))
                    continue
            elif use_original_query:
                if resolved_image_path and os.path.exists(resolved_image_path):
                    try:
                        with Image.open(resolved_image_path) as img:
                            original_width, original_height = img.size
                    except Exception:
                        pass
            
            obj_dict = {obj['id']: obj for obj in objects}
            
            image_candidates = []
            image_relation_idx = 0
            
            gt_relations_map = {}
            for relation in relations:
                subject_id = relation['subject_id']
                object_id = relation['object_id']
                gt_predicate = relation['predicate']
                if (subject_id, object_id) not in gt_relations_map:
                    gt_relations_map[(subject_id, object_id)] = []
                gt_relations_map[(subject_id, object_id)].append(gt_predicate)
            
            object_ids = list(obj_dict.keys())
            for i, subject_id in enumerate(object_ids):
                for j, object_id in enumerate(object_ids):
                    if i == j:
                        continue
                    
                    subject_obj = obj_dict[subject_id]
                    object_obj = obj_dict[object_id]
                    
                    subject_name = subject_obj['class_name'].strip()
                    object_name = object_obj['class_name'].strip()
                    total_pairs_checked += 1
                    
                    cot_description = None
                    key_formats = []
                    
                    key_formats.extend([
                        (str(image_id), subject_id, object_id),
                        (image_id, subject_id, object_id),
                    ])
                    if isinstance(image_id, str) and image_id.isdigit():
                        key_formats.append((int(image_id), subject_id, object_id))
                    
                    key_formats.extend([
                        (str(image_id), subject_name, object_name),
                        (image_id, subject_name, object_name),
                    ])
                    if isinstance(image_id, str) and image_id.isdigit():
                        key_formats.append((int(image_id), subject_name, object_name))
                    
                    for key_format in key_formats:
                        if key_format and key_format in cot_map:
                            cot_description = cot_map[key_format]
                            break
                    
                    if not cot_description or not cot_description.strip():
                        missing_cot_count += 1
                        continue
                    
                    # 使用CoT描述进行预测
                    predicate_scores = predict_relation(
                        model,
                        resolved_image_path,
                        subject_obj,
                        object_obj,
                        original_width,
                        original_height,
                        cot_description=cot_description,
                        predicate_vectors=predicate_vectors,
                        device=device,
                        use_original_query=use_original_query,
                        use_image=use_image,
                        image_dir=image_dir,
                    )
                    
                    if predicate_scores is None:
                        missing_cot_count += 1
                        continue
                    
                    has_gt = (subject_id, object_id) in gt_relations_map
                    gt_predicates = gt_relations_map.get((subject_id, object_id), [])
                    
                    if has_gt:
                        for gt_predicate in gt_predicates:
                            all_relations_info.append({
                                'relation_idx': -1,
                                'image_id': image_id,
                                'image_relation_idx': image_relation_idx,
                                'subject_id': subject_id,
                                'object_id': object_id,
                                'subject': subject_obj['class_name'],
                                'object': object_obj['class_name'],
                                'gt_predicate': gt_predicate
                            })
                            image_relation_idx += 1
                    
                    relation_idx_start = image_relation_idx - len(gt_predicates) if has_gt else -1
                    
                    for pred_score in predicate_scores:
                        is_correct = False
                        if has_gt and pred_score['predicate'] in gt_predicates:
                            is_correct = True
                        
                        relation_idx = -1
                        if is_correct and has_gt:
                            for idx, gt_pred in enumerate(gt_predicates):
                                if gt_pred == pred_score['predicate']:
                                    relation_idx = relation_idx_start + idx
                                    break
                        
                        candidate_item = {
                            'relation_idx': relation_idx,
                            'global_relation_idx': -1,
                            'image_id': image_id,
                            'subject_id': subject_id,
                            'object_id': object_id,
                            'subject': subject_obj['class_name'],
                            'object': object_obj['class_name'],
                            'gt_predicate': gt_predicates[0] if gt_predicates else None,
                            'gt_predicates': gt_predicates,
                            'predicted_predicate': pred_score['predicate'],
                            'similarity': pred_score['similarity'],
                            'is_correct': is_correct,
                            'has_gt': has_gt
                        }
                        image_candidates.append(candidate_item)
            
            per_image_candidates[image_id] = image_candidates
            processed_images += 1
            
            if processed_images % 5 == 0 or processed_images == total_images:
                image_status = "（使用图像）" if use_image else "（仅文本，不使用图像）"
                pct = processed_images * 100 // total_images if total_images else 0
                progress_queue.put(
                    (
                        worker_tag,
                        f"GPU{gpu_id} worker{worker_id}: 已处理 {processed_images}/{total_images} 张图片 {image_status} ({pct}%)",
                    )
                )
        
        matched_count = total_pairs_checked - missing_cot_count
        match_rate = (matched_count / total_pairs_checked * 100) if total_pairs_checked > 0 else 0
        if missing_cot_count > 0:
            progress_queue.put((
                worker_tag,
                f"⚠️  GPU{gpu_id} worker{worker_id}: 警告：{missing_cot_count}/{total_pairs_checked} 个配对因CoT描述为空而被跳过（匹配率: {match_rate:.1f}%）",
            ))
        else:
            progress_queue.put((
                worker_tag,
                f"✅ GPU{gpu_id} worker{worker_id}: 所有 {total_pairs_checked} 个配对都成功匹配到CoT描述",
            ))
        
        result_queue.put({
            'gpu_id': gpu_id,
            'worker_id': worker_id,
            'per_image_candidates': per_image_candidates,
            'all_relations_info': all_relations_info,
            'missing_cot_count': missing_cot_count,
            'total_pairs_checked': total_pairs_checked
        })
        
        progress_queue.put((worker_tag, f"✅ GPU{gpu_id} worker{worker_id}: 完成处理 {processed_images} 张图片"))
        
    except Exception as e:
        import traceback
        error_msg = f"❌ 错误: GPU{gpu_id} worker{worker_id} 处理失败: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)
        result_queue.put({
            'gpu_id': gpu_id,
            'worker_id': worker_id,
            'error': error_msg
        })
        progress_queue.put((worker_tag, error_msg))


def main():
    parser = argparse.ArgumentParser(description='Stage3: 使用Qwen3VLEmbedding模型（LoRA checkpoint）进行场景图关系预测与Per-Image Recall@50计算')
    parser.add_argument('--num_gpus', type=int, default=None,
                        help='指定使用的GPU数量（默认：使用所有可用GPU）')
    parser.add_argument('--input_file', type=str, default=INPUT_FILE,
                        help='输入文件路径')
    parser.add_argument('--stage2_file', type=str, default=STAGE2_OUTPUT_FILE,
                        help='Stage2输出文件路径')
    parser.add_argument('--output_file', type=str, default=OUTPUT_FILE,
                        help='输出文件路径')
    parser.add_argument('--model_path', type=str, default=MODEL_PATH,
                        help='Qwen3-VL-Embedding模型路径')
    parser.add_argument('--lora_checkpoint', type=str, default=LORA_CHECKPOINT,
                        help='LoRA checkpoint路径')
    parser.add_argument('--use_original_query', action='store_true', default=False,
                        help='是否在 CoT 前加上与三阶段脚本一致的坐标 + object_ref 前缀（默认：False）')
    parser.add_argument('--use_image', action='store_true', default=False,
                        help='是否使用图像进行推理（默认：False，仅使用CoT文本）')
    parser.add_argument('--image_dir', type=str, default='/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/VG_100K',
                        help='图像目录：JSON 中 image_path 为相对路径时从此目录拼接（默认：VG_100K）')
    parser.add_argument(
        '--cot_paragraph',
        type=str,
        default='full',
        choices=['full', 'twoParagraph', 'segments'],
        help="CoT：full=完整 stage2 文本（与三阶段默认一致）；twoParagraph=VISUAL+REASONING；segments=三阶段 extract_cot_segments 三段落重组",
    )
    parser.add_argument(
        '--predicate_templates_json',
        type=str,
        default=DEFAULT_PREDICATE_TEMPLATES_JSON,
        help=f'外置谓词多模板 JSON（与三阶段一致），默认: {DEFAULT_PREDICATE_TEMPLATES_JSON}',
    )
    parser.add_argument(
        '--no_predicate_templates_json',
        action='store_true',
        help='不使用外置 JSON，每谓词单句 The subject is <p> the object',
    )
    parser.add_argument(
        '--predicate_infer_chunk_size',
        type=int,
        default=128,
        help='预计算谓词向量时 encode_text 分块大小，防 OOM',
    )
    parser.add_argument(
        '--no_predicate_level_families',
        action='store_true',
        default=False,
        help='关闭 JSON 中 relation_families + family_templates 族级探针句',
    )
    parser.add_argument('--pooling', type=str, default='last', choices=['mean', 'last'],
                        help='池化方式：mean=对非padding token做平均，last=取最后一个非padding token的表示（默认：mean）')
    parser.add_argument(
        '--full_output',
        action='store_true',
        default=False,
        help=(
            '保存完整 JSON（每 pair×50 谓词、all_relations、top100、per_image_results、mean_recall_per_predicate）；'
            '默认关闭=轻量：仅 per_image_all_candidates（每 pair 一条 argmax，字段精简）+ 精简 summary，供 evaluate_stage3_ovsgg.py'
        ),
    )
    parser.add_argument(
        '--num_workers_per_gpu',
        type=int,
        default=2,
        help='每块 GPU 上并行 worker 数（每 worker 独立加载一份模型；默认 1；>1 时切分该卡图片子集，显存约按 worker 数倍增）',
    )
    args = parser.parse_args()
    
    # 确定使用的GPU数量（默认使用所有可用GPU）
    num_gpus_to_use = args.num_gpus
    if num_gpus_to_use is None:
        num_gpus_to_use = os.environ.get('NUM_GPUS')
        if num_gpus_to_use is not None:
            num_gpus_to_use = int(num_gpus_to_use)
        # 如果仍然为None，将在后面自动使用所有GPU
    
    # 确定文件路径
    input_file = args.input_file if args.input_file else INPUT_FILE
    stage2_file = args.stage2_file if args.stage2_file else STAGE2_OUTPUT_FILE
    output_file = args.output_file if args.output_file else OUTPUT_FILE
    model_path = args.model_path if args.model_path else MODEL_PATH
    
    # 确定LoRA checkpoint路径
    lora_checkpoint = args.lora_checkpoint if args.lora_checkpoint else LORA_CHECKPOINT
    
    # 如果lora_checkpoint中有config.json，尝试读取model_path
    config_path = os.path.join(lora_checkpoint, "config.json")
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                checkpoint_config = json.load(f)
                if 'model_path' in checkpoint_config:
                    config_model_path = checkpoint_config['model_path']
                    # 验证路径是否存在，如果不存在则使用默认路径
                    if os.path.exists(config_model_path):
                        model_path = config_model_path
                        print(f"📂 从checkpoint config读取model_path: {model_path}")
                    else:
                        print(f"⚠️  警告: checkpoint config中的model_path不存在: {config_model_path}")
                        print(f"📂 使用默认model_path: {model_path}")
        except Exception as e:
            print(f"⚠️  警告: 无法读取checkpoint config: {e}")
    
    print("="*80)
    print("Stage3 Qwen3VLEmbedding (LoRA): 使用Stage2的CoT数据进行场景图关系预测与Per-Image Recall@50计算")
    print("="*80)
    print(f"\n配置选项:")
    print(f"  模型路径: {model_path}")
    print(f"  LoRA checkpoint: {lora_checkpoint}")
    print(f"  使用原始 query 前缀: {'是' if args.use_original_query else '否'}")
    print(f"  使用图像: {'是' if args.use_image else '否'}")
    if args.use_image:
        print(f"  图像目录: {args.image_dir}")
    tmpl_path = None if args.no_predicate_templates_json else args.predicate_templates_json
    use_lvl = not args.no_predicate_level_families
    print(f"  谓词探针模板: {'单句模式' if tmpl_path is None else tmpl_path}")
    print(f"  Level annotation (族级模板): {'开' if use_lvl and tmpl_path else '关'}")
    print(f"  谓词 encode 分块: {args.predicate_infer_chunk_size}")
    print(f"  CoT段落模式: {args.cot_paragraph}")
    print(f"  保存格式: {'完整 (--full_output)' if args.full_output else '轻量（默认）'}")
    nwp = max(1, int(args.num_workers_per_gpu))
    print(f"  每 GPU worker 数: {nwp}（总并行进程约 {nwp} × 所用 GPU 数）")
    if nwp > 1:
        print("  ⚠️  每卡多 worker 会加载多份模型，请确认显存充足；CUDA 上多流并发由驱动调度，提速因模型与批次而异")
    print("="*80)
    
    if not torch.cuda.is_available():
        print("❌ 错误: 未检测到CUDA设备")
        return
    
    total_gpus = torch.cuda.device_count()
    print(f"\n🔍 检测到 {total_gpus} 个GPU设备")
    for i in range(total_gpus):
        gpu_name = torch.cuda.get_device_name(i)
        print(f"   GPU {i}: {gpu_name}")
    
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
    cot_map = load_stage2_cot_data(stage2_file, cot_paragraph=args.cot_paragraph)
    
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
    
    # 数据分片：先按 GPU 切条，再在每卡内按 worker 切分子分片（与 predict_scene_graph_recall_stage3 一致）
    num_workers_per_gpu = max(1, int(args.num_workers_per_gpu))
    print(
        f"\n📊 数据分片: {total_images} 张图 → {num_gpus} 块 GPU，每卡最多 {num_workers_per_gpu} 个 worker"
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
            f"   GPU {g}: {len(chunk)} 张 (索引 {g_start}-{g_end - 1}) → {n_sub} 个 worker 子分片"
        )

    if not data_jobs:
        print("❌ 错误: 没有可分配的数据分片")
        return

    print(
        f"\n🚀 启动 {len(data_jobs)} 个推理进程（{num_gpus} GPU × 每卡至多 {num_workers_per_gpu} worker）...\n"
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
                lora_checkpoint,
                predicate_vectors_dict,
                gpu_predicate_locks,
                shared_cot_map,
                result_queue,
                progress_queue,
                args.use_original_query,
                args.use_image,
                args.image_dir,
                args.pooling,
                predicate_templates_json,
                args.predicate_infer_chunk_size,
                not args.no_predicate_level_families,
            ),
        )
        p.start()
        processes.append(p)
        print(f"   ✅ 启动 GPU{gpu_id} worker{worker_id}（{len(shard)} 张图）")
    
    # 监控进度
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
    last_print_time = time.time()
    print_interval = 0.5
    
    while len(completed_workers) < len(processes):
        current_time = time.time()
        if current_time - last_print_time >= print_interval or not progress_queue.empty():
            print_progress()
            last_print_time = current_time
        
        try:
            result = result_queue.get(timeout=0.1)
            wid = result.get('worker_id', 0)
            wkey = (result['gpu_id'], wid)
            if 'error' in result:
                print(f"\n❌ {result['error']}", flush=True)
                completed_workers.add(wkey)
            else:
                all_results[wkey] = result
                completed_workers.add(wkey)
                print(f"\n   ✅ GPU {result['gpu_id']} worker{wid} 完成", flush=True)
        except Exception:
            pass
    
    print_progress()
    
    for p in processes:
        p.join()
        p.terminate()

    manager.shutdown()

    print("\n✅ 所有 GPU / worker 处理完成，正在合并结果...")
    
    # 合并所有 worker 的结果（各子分片 image 互不重叠）
    per_image_candidates = {}
    all_relations_info = []
    total_missing_cot_count = 0
    total_pairs_checked_all = 0
    
    for wkey in sorted(all_results.keys()):
        result = all_results[wkey]
        if 'error' in result:
            print(f"⚠️  警告: GPU {wkey[0]} worker{wkey[1]} 的结果包含错误，跳过合并")
            continue
        
        for image_id, candidates in result['per_image_candidates'].items():
            per_image_candidates[image_id] = candidates

        total_missing_cot_count += result.get('missing_cot_count', 0)
        total_pairs_checked_all += result.get('total_pairs_checked', 0)
    
    # 重新分配关系索引
    print("   重新分配关系索引...")
    global_relation_idx = 0
    
    for image_id in sorted(per_image_candidates.keys()):
        candidates = per_image_candidates[image_id]
        image_relation_idx = 0
        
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
    
    print(f"\n✅ 预测完成！")
    print(f"   总图片数: {len(per_image_candidates)}")
    if len(per_image_candidates) == 0:
        print("⚠️  警告: 没有处理任何图片，结果为空")
        return
    print(f"   总GT关系数: {len(all_relations_info)}")
    total_candidates = sum(len(candidates) for candidates in per_image_candidates.values())
    print(f"   总候选预测数: {total_candidates}")
    print(f"   检查的配对总数: {total_pairs_checked_all}")
    print(f"   缺失CoT描述的样本数: {total_missing_cot_count}")
    if total_candidates == 0:
        print("⚠️  警告: 没有生成任何候选预测")
    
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
    
    # 计算Per-Image Recall@50
    print("\n📊 计算Per-Image Recall@50（每张图片独立计算再平均）...")
    recall_results = calculate_average_recall_at_k(per_image_candidates, k=50)
    
    # 计算Mean Recall@50
    print("\n📊 计算Mean Recall@50（针对所有谓词类别）...")
    mean_recall_results = calculate_mean_recall_per_predicate(per_image_candidates, PREDICATES, k=50)
    
    print("\n" + "="*80)
    print("评估结果 (Per-Image Recall@50)")
    print("="*80)
    print(f"平均 Recall@{recall_results['k']}: {recall_results['avg_recall@k']:.4f} ({recall_results['avg_recall@k']*100:.2f}%)")
    print(f"总图片数: {recall_results['total_images']}")
    print(f"总召回关系数: {recall_results['total_recalled_relations']}/{recall_results['total_gt_relations']}")
    
    if len(recall_results['per_image_results']) > 0:
        avg_total_pairs = sum(r.get('total_pairs', 0) for r in recall_results['per_image_results']) / len(
            recall_results['per_image_results']
        )
        avg_gt_pairs = sum(r.get('gt_pairs', 0) for r in recall_results['per_image_results']) / len(
            recall_results['per_image_results']
        )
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
    
    # 显示每个谓词的recall
    print("\n谓词类别Recall详情（按recall排序）:")
    sorted_predicates = sorted(
        mean_recall_results['per_predicate_recall'].items(),
        key=lambda x: x[1]['recall'],
        reverse=True
    )
    
    predicates_with_gt = [(pred, stats) for pred, stats in sorted_predicates if stats['total'] > 0]
    
    if len(predicates_with_gt) > 0:
        print("\n  Top-10 表现最好的谓词:")
        for i, (pred, stats) in enumerate(predicates_with_gt[:10], 1):
            print(f"    {i:2d}. {pred:20s}: R={stats['recall']:.4f} ({stats['hit']:3d}/{stats['total']:3d})")
        
        if len(predicates_with_gt) > 10:
            print("\n  Bottom-10 表现最差的谓词:")
            for i, (pred, stats) in enumerate(predicates_with_gt[-10:], 1):
                print(f"    {i:2d}. {pred:20s}: R={stats['recall']:.4f} ({stats['hit']:3d}/{stats['total']:3d})")

    per_image_recalls = [r['recall@k'] for r in recall_results['per_image_results']]
    if per_image_recalls:
        print(f"\nRecall分布统计:")
        print(f"  最大值: {max(per_image_recalls):.4f}")
        print(f"  最小值: {min(per_image_recalls):.4f}")
        print(f"  中位数: {sorted(per_image_recalls)[len(per_image_recalls) // 2]:.4f}")

    per_image_top100_candidates = {}
    total_top100_candidates = 0
    if args.full_output:
        print("\n📦 正在整理每张图片的Top-100候选结果...")
        for image_id, candidates in per_image_candidates.items():
            sorted_candidates = sorted(candidates, key=lambda x: x['similarity'], reverse=True)
            top100 = sorted_candidates[: min(100, len(sorted_candidates))]
            per_image_top100_candidates[image_id] = top100
            total_top100_candidates += len(top100)
        print(f"   收集了 {len(per_image_top100_candidates)} 张图片的Top-100候选")
        print(f"   总候选数: {total_top100_candidates}")

    if args.full_output:
        print("\n📦 正在整理每张图片的所有候选结果（完整：每 pair×50 谓词）...")
        per_image_all_candidates = {}
        total_all_candidates = 0
        for image_id, candidates in per_image_candidates.items():
            sorted_candidates = sorted(candidates, key=lambda x: x['similarity'], reverse=True)
            per_image_all_candidates[image_id] = sorted_candidates
            total_all_candidates += len(sorted_candidates)
        print(f"   收集了 {len(per_image_all_candidates)} 张图片的全部谓词级候选")
        print(f"   总候选行数: {total_all_candidates}")
    else:
        print("\n📦 轻量整理：每 pair 仅保留 similarity 最高谓词（排除 no relation，与 evaluate_stage3_ovsgg 一致）...")
        per_image_all_candidates = {}
        total_all_candidates = 0
        for image_id, candidates in per_image_candidates.items():
            lite = collapse_to_pair_top1_minimal(candidates, exclude_no_relation=True)
            per_image_all_candidates[image_id] = lite
            total_all_candidates += len(lite)
        print(f"   共 {len(per_image_all_candidates)} 张图，写入 pair 级行数合计: {total_all_candidates}")

    # 保存结果
    print(f"\n💾 正在保存结果到: {output_file}")
    summary_common = {
        'evaluation_method': 'stage3-with-cot-qwen3vlemb-lora',
        'framework': 'qwen3vl-embedding-lora',
        'save_format': 'full' if args.full_output else 'lite',
        'model_path': model_path,
        'lora_checkpoint': lora_checkpoint,
        'stage2_file': stage2_file,
        'cot_paragraph': args.cot_paragraph,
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
        'predicate_probe': 'multi_template_max_sim',
        'pooling': args.pooling,
        'total_images': len(per_image_candidates),
        'total_gt_relations': len(all_relations_info),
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
        'missing_cot_count': total_missing_cot_count,
        'total_pairs_checked': total_pairs_checked_all,
    }
    if args.full_output:
        summary_common['total_top100_candidates'] = total_top100_candidates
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
    
    try:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
    except Exception as e:
        print(f"❌ 错误: 无法创建输出目录: {os.path.dirname(output_file)} (error: {str(e)})")
        return
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print("✅ 结果已保存！")
    except Exception as e:
        print(f"❌ 错误: 保存结果文件失败: {output_file} (error: {str(e)})")
        return
    
    # 显示样例
    print("\n" + "="*80)
    print("Per-Image Recall样例（前5张图片）")
    print("="*80)
    for i, img_result in enumerate(recall_results['per_image_results'][:5], 1):
        print(f"\n{i}. 图片#{img_result['image_id']}")
        print(f"   Recall@50: {img_result['recall@k']:.4f} ({img_result['recall@k']*100:.2f}%)")
        print(f"   召回: {img_result['recalled_relations']}/{img_result['total_gt_relations']} 关系")
        actual_k_info = f" (实际取{img_result['actual_k']}个)" if img_result['actual_k'] < img_result['k'] else ""
        print(f"   候选数: {img_result['total_candidates']} (Top-{img_result['k']}中取{img_result['top_k_candidates']}个{actual_k_info})")


if __name__ == "__main__":
    # 设置multiprocessing启动方法为'spawn'
    try:
        import multiprocessing
        if multiprocessing.get_start_method(allow_none=True) != 'spawn':
            multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    
    main()
