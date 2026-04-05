#!/usr/bin/env python
"""
Stage3 Qwen3VLEmbedding 评测脚本（使用LoRA + MLP checkpoint，基于ms-swift框架）

使用方法：
    # 基本使用（自动使用所有GPU，不使用图像）
    python eval_stage3_qwen3vl_emb_lora_mlp_swift.py
    
    # 使用图像
    python eval_stage3_qwen3vl_emb_lora_mlp_swift.py --use_image
    
    # 指定GPU数量
    python eval_stage3_qwen3vl_emb_lora_mlp_swift.py --num_gpus 4
    
    # 指定所有参数
    python eval_stage3_qwen3vl_emb_lora_mlp_swift.py \
        --input_file /path/to/input.json \
        --stage2_file /path/to/stage2_output.json \
        --output_file /path/to/output.json \
        --model_path /path/to/Qwen3-VL-Embedding-2B \
        --checkpoint /path/to/lora_mlp/checkpoint \
        --num_gpus 4 \
        --use_image \
        --image_dir /path/to/image/directory
    
    # 使用自定义图像目录
    python eval_stage3_qwen3vl_emb_lora_mlp_swift.py --use_image --image_dir /custom/path/to/images
    
    # 使用twoParagraph模式（只使用VISUAL_EVIDENCE和REASONING_THINKING两个段落）
    python eval_stage3_qwen3vl_emb_lora_mlp_swift.py --cot_paragraph twoParagraph
    
    # 使用full模式（默认，使用完整的stage2_generated_description）
    python eval_stage3_qwen3vl_emb_lora_mlp_swift.py --cot_paragraph full
    
    # 禁用MLP投影（直接使用原始embedding）
    python eval_stage3_qwen3vl_emb_lora_mlp_swift.py --no_mlp
    
    # 启用MLP投影（默认）
    python eval_stage3_qwen3vl_emb_lora_mlp_swift.py --use_mlp
"""
import os
import sys
import json
import math
import argparse
import re
from typing import Dict, Any, List, Optional, Tuple
from multiprocessing import Process, Queue, Manager
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from peft import PeftModel

# 添加ms-swift根目录到Python路径
script_dir = os.path.dirname(os.path.abspath(__file__))
ms_swift_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
if ms_swift_root not in sys.path:
    sys.path.insert(0, ms_swift_root)

# 导入ms-swift推理引擎
from swift.infer_engine import InferRequest, TransformersEngine

# Add the train directory to path for ProjectionHead
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'train'))
from mlp import ProjectionHead


def check_flash_attention_support():
    """检查Flash Attention支持情况"""
    try:
        if not torch.cuda.is_available():
            return False, "CUDA不可用"
        
        device_capability = torch.cuda.get_device_capability()
        major, minor = device_capability
        compute_capability = major * 10 + minor
        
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
    """配置注意力机制类型"""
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
        
        pytorch_version = torch.__version__
        major, minor = map(int, pytorch_version.split('.')[:2])
        
        if major >= 2:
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


# Model wrapper with LoRA and MLP checkpoint loading using ms-swift
class TransformersEngineWithLoRAAndMLP:
    """
    Wrapper that uses ms-swift TransformersEngine with LoRA checkpoint and MLP projection head.
    """
    
    def __init__(
        self,
        model_path: str,
        checkpoint: str,
        use_image: bool = True,
        gpu_id: Optional[int] = None,
        attn_impl: str = "sdpa",
        use_mlp: bool = True
    ):
        self.use_image = use_image
        self.use_mlp = use_mlp
        self.device = f'cuda:{gpu_id}' if gpu_id is not None else 'cuda:0'
        
        # GPU identifier for multi-GPU environments
        gpu_prefix = f"[GPU{gpu_id}] " if gpu_id is not None else ""
        
        # Load checkpoint config to get MLP parameters
        config_path = os.path.join(checkpoint, "config.json")
        checkpoint_config = {}
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    checkpoint_config = json.load(f)
                    print(f"{gpu_prefix}📂 Loaded checkpoint config from: {config_path}")
            except Exception as e:
                print(f"{gpu_prefix}⚠️  Warning: Failed to load checkpoint config: {e}")
        
        # Load LoRA checkpoint
        print(f"{gpu_prefix}📂 Loading model with LoRA checkpoint from: {checkpoint}")
        if not os.path.exists(checkpoint):
            raise ValueError(f"Checkpoint not found: {checkpoint}")
        
        # Check if adapter_config.json exists
        adapter_config_path = os.path.join(checkpoint, "adapter_config.json")
        if not os.path.exists(adapter_config_path):
            raise ValueError(f"adapter_config.json not found in checkpoint: {checkpoint}")
        
        # Load TransformersEngine with LoRA adapter
        # Method: Use adapters parameter to load LoRA
        try:
            self.engine = TransformersEngine(
                model_path,
                task_type='embedding',
                torch_dtype=torch.float16,
                attn_impl=attn_impl,
                device_map={'': gpu_id} if gpu_id is not None else None,
                adapters=[checkpoint]  # Load LoRA adapter
            )
            print(f"{gpu_prefix}✅ TransformersEngine with LoRA loaded successfully")
        except Exception as e:
            # Fallback: Load PeftModel manually and pass to TransformersEngine
            print(f"{gpu_prefix}⚠️  Warning: Failed to load LoRA via adapters parameter: {e}")
            print(f"{gpu_prefix}   尝试备用方法：手动加载PeftModel...")
            
            # This would require importing the base model first
            # For now, we'll raise an error and let user know
            raise ValueError(f"Failed to load LoRA adapter. Please check checkpoint path: {checkpoint}")
        
        # Load MLP projection head (if enabled)
        self.query_projection = None
        if self.use_mlp:
            mlp_path = os.path.join(checkpoint, "query_projection.pt")
            if os.path.exists(mlp_path):
                print(f"{gpu_prefix}📂 Loading MLP projection head from: {mlp_path}")
                
                # Get MLP parameters from config or use defaults
                mlp_input_dim = checkpoint_config.get('mlp_input_dim', 2048)
                mlp_hidden_dim = checkpoint_config.get('mlp_hidden_dim', 2048)
                mlp_output_dim = checkpoint_config.get('mlp_output_dim', 2048)
                mlp_dropout = checkpoint_config.get('mlp_dropout', 0.1)
                
                # Create MLP projection head
                self.query_projection = ProjectionHead(
                    input_dim=mlp_input_dim,
                    hidden_dim=mlp_hidden_dim,
                    output_dim=mlp_output_dim,
                    dropout=mlp_dropout
                )
                
                # Load MLP weights
                try:
                    mlp_state_dict = torch.load(mlp_path, map_location='cpu')
                    self.query_projection.load_state_dict(mlp_state_dict)
                    self.query_projection.eval()
                    
                    # Move MLP to the same device as the engine
                    self.query_projection = self.query_projection.to(self.device)
                    
                    # Freeze MLP parameters
                    for param in self.query_projection.parameters():
                        param.requires_grad = False
                    
                    # Calculate MLP parameters
                    mlp_params = sum(p.numel() for p in self.query_projection.parameters())
                    print(f"{gpu_prefix}✅ MLP projection head loaded successfully")
                    print(f"{gpu_prefix}📊 MLP Parameters:")
                    print(f"{gpu_prefix}  Input dim: {mlp_input_dim}")
                    print(f"{gpu_prefix}  Hidden dim: {mlp_hidden_dim}")
                    print(f"{gpu_prefix}  Output dim: {mlp_output_dim}")
                    print(f"{gpu_prefix}  Total parameters: {mlp_params:,}")
                    print(f"{gpu_prefix}" + "="*60 + "\n")
                except Exception as e:
                    raise ValueError(f"Failed to load MLP projection head from {mlp_path}: {e}")
            else:
                print(f"{gpu_prefix}⚠️  警告: MLP投影头文件不存在: {mlp_path}，但use_mlp=True，将不使用MLP")
                self.use_mlp = False
        else:
            print(f"{gpu_prefix}ℹ️  MLP投影已禁用（use_mlp=False），将直接使用原始embedding")
    
    def infer(self, infer_requests: List[InferRequest]) -> List[torch.Tensor]:
        """
        使用TransformersEngine进行推理，并根据use_mlp决定是否应用MLP投影
        
        Args:
            infer_requests: List of InferRequest objects
            
        Returns:
            List of embedding tensors [batch_size, embedding_dim] or [batch_size, mlp_output_dim]
        """
        # Use TransformersEngine to get embeddings
        resp_list = self.engine.infer(infer_requests)
        
        # Extract embeddings and optionally apply MLP projection
        embeddings = []
        for resp in resp_list:
            embedding = torch.tensor(resp.data[0].embedding)  # [embedding_dim]
            # Move to device if needed
            if embedding.device != self.device:
                embedding = embedding.to(self.device)
            
            # Apply MLP projection if enabled
            if self.use_mlp and self.query_projection is not None:
                with torch.no_grad():
                    embedding = embedding.unsqueeze(0)  # [1, embedding_dim]
                    embedding_projected = self.query_projection(embedding)  # [1, mlp_output_dim]
                    embeddings.append(embedding_projected.squeeze(0))  # [mlp_output_dim]
            else:
                # Return original embedding without MLP projection
                embeddings.append(embedding)  # [embedding_dim]
        
        return embeddings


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

# Default file paths
STAGE2_OUTPUT_FILE = "/public/home/xiaojw2025/Data/stage2/grpo_alldiv/qwen3emb_2000_01_A40_200steps.json"
INPUT_FILE = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json"
OUTPUT_FILE = "/public/home/xiaojw2025/Data/stage3/qwen3emb_best_2000_01_A40_grpo_alldiv_200steps.json"
MODEL_PATH = "/public/home/xiaojw2025/.cache/modelscope/hub/models/Qwen/Qwen3-VL-Embedding-2B"
CHECKPOINT = "/public/home/xiaojw2025/Workspace/VLM2Vec/models/best_model_eval"


def extract_two_paragraphs(cot_description):
    """
    从CoT描述中提取VISUAL_EVIDENCE和REASONING_THINKING两个段落
    
    Args:
        cot_description: 完整的CoT描述文本
        
    Returns:
        tuple: (extracted_text, is_valid)
            - extracted_text: 提取的两个段落组合的文本，如果缺失则返回None
            - is_valid: 是否两个段落都存在且非空
    """
    visual_evidence_pattern = r'<VISUAL_EVIDENCE>(.*?)</VISUAL_EVIDENCE>'
    reasoning_thinking_pattern = r'<REASONING_THINKING>(.*?)</REASONING_THINKING>'
    
    visual_match = re.search(visual_evidence_pattern, cot_description, re.DOTALL | re.IGNORECASE)
    reasoning_match = re.search(reasoning_thinking_pattern, cot_description, re.DOTALL | re.IGNORECASE)
    
    visual_text = visual_match.group(1).strip() if visual_match else None
    reasoning_text = reasoning_match.group(1).strip() if reasoning_match else None
    
    # 如果任一段落缺失或为空，返回无效
    if not visual_text or not reasoning_text:
        return None, False
    
    # 组合两个段落
    combined_text = f"<VISUAL_EVIDENCE>{visual_text}</VISUAL_EVIDENCE>\n<REASONING_THINKING>{reasoning_text}</REASONING_THINKING>"
    return combined_text, True


def load_stage2_cot_data(stage2_file, cot_paragraph='full'):
    """
    加载stage2的输出文件，建立(image_id, subject_id, object_id) -> CoT描述的映射
    
    Args:
        stage2_file: Stage2输出文件路径
        cot_paragraph: CoT段落模式
            - 'full': 使用完整的stage2_generated_description
            - 'twoParagraph': 只使用VISUAL_EVIDENCE和REASONING_THINKING两个段落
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
    skipped_missing_paragraphs = 0
    
    for result in results:
        image_id = result['image_id']
        subject_id = result.get('subject_id', None)
        object_id = result.get('object_id', None)
        subject = result['subject'].strip()
        object_name = result['object'].strip()
        cot_description_raw = result.get('stage2_generated_description', '').strip()
        
        if not cot_description_raw:
            skipped_empty_cot += 1
            continue
        
        # 根据cot_paragraph模式处理CoT描述
        if cot_paragraph == 'twoParagraph':
            cot_description, is_valid = extract_two_paragraphs(cot_description_raw)
            if not is_valid:
                skipped_missing_paragraphs += 1
                continue
        else:  # 'full'
            cot_description = cot_description_raw
        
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
    valid_entries = unique_entries - skipped_empty_cot - skipped_missing_paragraphs
    total_keys = len(cot_map)
    print(f"   ✓ 加载了 {valid_entries} 个有效CoT描述（共 {total_keys} 个key格式）")
    if skipped_empty_cot > 0:
        print(f"   ⚠️  跳过了 {skipped_empty_cot} 个空CoT描述")
    if skipped_missing_paragraphs > 0:
        print(f"   ⚠️  跳过了 {skipped_missing_paragraphs} 个缺失必需段落的CoT描述（twoParagraph模式）")
    return cot_map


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


def predict_relation(engine, image_path, subject_obj, object_obj, 
                     original_width, original_height, cot_description, 
                     predicate_vectors=None, use_image=False, image_dir=None):
    """
    预测关系，使用stage2的CoT描述（使用ms-swift InferRequest）
    """
    if not cot_description or not cot_description.strip():
        return None
    
    # 构建查询文本（CoT描述）
    query_text = cot_description.strip()
    
    # 决定是否加载图像
    image = None
    if use_image:
        try:
            resolved_image_path = resolve_image_path(image_path, image_dir)
            if resolved_image_path and os.path.exists(resolved_image_path):
                image = Image.open(resolved_image_path).convert('RGB')
        except Exception as e:
            print(f"⚠️  错误: 无法加载图像 {image_path}: {str(e)}")
            image = None
    
    # 构建推理请求
    infer_request = InferRequest(
        messages=[{
            'role': 'user',
            'content': query_text
        }],
        images=[image] if image else None
    )
    
    # 执行推理（会应用MLP投影）
    try:
        query_embeddings_list = engine.infer([infer_request])
        query_embedding = query_embeddings_list[0]  # [mlp_output_dim]
    except Exception as e:
        print(f"❌ 推理失败: {str(e)}")
        return None
    
    # 计算与所有谓词的相似度
    predicate_scores = []
    
    if predicate_vectors is not None:
        # 使用预计算的谓词向量（已经应用了MLP projection）
        query_emb_tensor = query_embedding.unsqueeze(0) if query_embedding.dim() == 1 else query_embedding
        for i, predicate in enumerate(PREDICATES):
            pred_vec = predicate_vectors[i:i+1] if predicate_vectors[i].dim() == 1 else predicate_vectors[i].unsqueeze(0)
            # 直接计算点积（与predict_scene_graph_recall_stage3.py一致）
            similarity = (query_emb_tensor * pred_vec).sum().item()
            predicate_scores.append({
                'predicate': predicate,
                'similarity': similarity
            })
    else:
        # 实时编码谓词（会应用MLP projection）
        for predicate in PREDICATES:
            predicate_text = f"The subject is {predicate} the object."
            pred_request = InferRequest(messages=[{
                'role': 'user',
                'content': predicate_text
            }])
            pred_embeddings_list = engine.infer([pred_request])
            pred_embedding = pred_embeddings_list[0]  # [mlp_output_dim]
            
            query_emb_tensor = query_embedding.unsqueeze(0) if query_embedding.dim() == 1 else query_embedding
            pred_emb_tensor = pred_embedding.unsqueeze(0) if pred_embedding.dim() == 1 else pred_embedding
            # 直接计算点积（与predict_scene_graph_recall_stage3.py一致）
            similarity = (query_emb_tensor * pred_emb_tensor).sum().item()
            predicate_scores.append({
                'predicate': predicate,
                'similarity': similarity
            })
    
    return predicate_scores


def precompute_predicate_vectors(engine, predicates, progress_queue=None, gpu_id=None):
    """
    预计算所有谓词的向量表示（已经应用了MLP projection）
    """
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 开始预计算谓词向量（含MLP投影）..."))
    
    # 批量构建所有谓词的请求
    infer_requests = []
    for predicate in predicates:
        predicate_text = f"The subject is {predicate} the object."
        infer_requests.append(InferRequest(messages=[{
            'role': 'user',
            'content': predicate_text
        }]))
    
    # 批量推理（会应用MLP投影）
    predicate_embeddings = engine.infer(infer_requests)
    
    # 转换为tensor列表
    predicate_vectors = []
    for embedding in predicate_embeddings:
        if isinstance(embedding, torch.Tensor):
            predicate_vectors.append(embedding.unsqueeze(0) if embedding.dim() == 1 else embedding)
        else:
            # 如果返回的不是tensor，转换为tensor
            predicate_vectors.append(torch.tensor(embedding).unsqueeze(0) if not isinstance(embedding, torch.Tensor) or embedding.dim() == 1 else torch.tensor(embedding))
    
    # 堆叠成一个tensor: [num_predicates, mlp_output_dim]
    predicate_vectors = torch.cat(predicate_vectors, dim=0)
    
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 谓词向量预计算完成，shape: {predicate_vectors.shape}"))
    
    return predicate_vectors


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


def process_data_shard(gpu_id, data_shard, model_path, checkpoint, predicate_vectors_dict, 
                       cot_map, result_queue, progress_queue, use_image=False, image_dir=None, attn_impl="sdpa", use_mlp=True):
    """
    在指定GPU上处理数据分片（使用ms-swift TransformersEngine）
    """
    device = f'cuda:{gpu_id}'
    torch.cuda.set_device(gpu_id)
    
    try:
        # 加载模型
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 开始加载模型（LoRA + MLP，ms-swift）..."))
        
        engine = TransformersEngineWithLoRAAndMLP(
            model_path=model_path,
            checkpoint=checkpoint,
            use_image=use_image,
            gpu_id=gpu_id,
            attn_impl=attn_impl,
            use_mlp=use_mlp
        )
        
        progress_queue.put((gpu_id, f"GPU{gpu_id}: ✅ 模型加载完成（LoRA + MLP，ms-swift）"))
        
        # 获取或预计算谓词向量（已经应用了MLP projection）
        if gpu_id not in predicate_vectors_dict:
            predicate_vectors = precompute_predicate_vectors(
                engine, PREDICATES,
                progress_queue=progress_queue, gpu_id=gpu_id
            )
            predicate_vectors_dict[gpu_id] = predicate_vectors.cpu()
        else:
            predicate_vectors = predicate_vectors_dict[gpu_id].to(device)
            progress_queue.put((gpu_id, f"GPU{gpu_id}: 使用共享谓词向量，开始处理图片..."))
        
        # 处理该GPU的数据分片
        per_image_candidates = {}
        all_relations_info = []
        processed_images = 0
        total_images = len(data_shard)
        missing_cot_count = 0
        total_pairs_checked = 0
        
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 开始处理 {total_images} 条图片数据记录"))
        
        for img_idx, img_data in enumerate(data_shard):
            image_id = img_data['image_id']
            image_path = img_data['image_path']
            objects = img_data['objects']
            relations = img_data['relations']
            
            # 解析图像路径（如果是相对路径，拼接image_dir）
            resolved_image_path = resolve_image_path(image_path, image_dir)
            
            # 获取图像尺寸（仅在使用图像时获取）
            original_width, original_height = 1024, 1024  # 默认尺寸
            if use_image:
                # 如果使用图像，检查图像是否存在
                if not resolved_image_path or not os.path.exists(resolved_image_path):
                    error_msg = f"⚠️  错误: 图像不存在，跳过该图片 (image_id: {image_id}, image_path: {resolved_image_path})"
                    progress_queue.put((gpu_id, f"GPU{gpu_id}: {error_msg}"))
                    continue
                try:
                    with Image.open(resolved_image_path) as img:
                        original_width, original_height = img.size
                except Exception as e:
                    error_msg = f"⚠️  错误: 无法打开图像，跳过该图片 (image_id: {image_id}, error: {str(e)})"
                    progress_queue.put((gpu_id, f"GPU{gpu_id}: {error_msg}"))
                    continue
            # 如果不使用图像，直接使用默认尺寸，不进行任何图像文件操作
            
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
                    
                    # 使用CoT描述进行预测（会应用MLP projection）
                    predicate_scores = predict_relation(
                        engine, resolved_image_path,
                        subject_obj, object_obj,
                        original_width, original_height,
                        cot_description=cot_description,
                        predicate_vectors=predicate_vectors,
                        use_image=use_image,
                        image_dir=image_dir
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
                progress_queue.put((gpu_id, f"GPU{gpu_id}: 已处理 {processed_images}/{total_images} 条图片数据记录 {image_status} ({processed_images*100//total_images}%)"))
        
        matched_count = total_pairs_checked - missing_cot_count
        match_rate = (matched_count / total_pairs_checked * 100) if total_pairs_checked > 0 else 0
        if missing_cot_count > 0:
            progress_queue.put((gpu_id, f"⚠️  GPU{gpu_id}: 警告：{missing_cot_count}/{total_pairs_checked} 个配对因CoT描述为空而被跳过（匹配率: {match_rate:.1f}%）"))
        else:
            progress_queue.put((gpu_id, f"✅ GPU{gpu_id}: 所有 {total_pairs_checked} 个配对都成功匹配到CoT描述"))
        
        result_queue.put({
            'gpu_id': gpu_id,
            'per_image_candidates': per_image_candidates,
            'all_relations_info': all_relations_info,
            'missing_cot_count': missing_cot_count,
            'total_pairs_checked': total_pairs_checked
        })
        
        progress_queue.put((gpu_id, f"✅ GPU{gpu_id}: 完成处理 {processed_images} 条图片数据记录"))
        
    except Exception as e:
        import traceback
        error_msg = f"❌ 错误: GPU{gpu_id} 处理失败: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)
        result_queue.put({
            'gpu_id': gpu_id,
            'error': error_msg
        })
        progress_queue.put((gpu_id, error_msg))


def main():
    parser = argparse.ArgumentParser(description='Stage3: 使用Qwen3VLEmbedding模型（LoRA + MLP checkpoint，ms-swift）进行场景图关系预测与Per-Image Recall@50计算')
    parser.add_argument('--num_gpus', type=int, default=None,
                        help='指定使用的GPU数量（默认：使用所有可用GPU）')
    parser.add_argument('--input_file', type=str, default=None,
                        help='输入文件路径')
    parser.add_argument('--stage2_file', type=str, default=None,
                        help='Stage2输出文件路径')
    parser.add_argument('--output_file', type=str, default=None,
                        help='输出文件路径')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Qwen3-VL-Embedding模型路径')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='LoRA + MLP checkpoint路径')
    parser.add_argument('--use_image', action='store_true', default=False,
                        help='是否使用图像进行推理（默认：False，仅使用CoT文本）')
    parser.add_argument('--image_dir', type=str, default='/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/VG_100K',
                        help='图像目录路径（默认：/public/home/wangby2025/plusLab/data/vg/VG150）。如果输入JSON中的image_path是相对路径或文件名，将从此目录读取')
    parser.add_argument('--cot_paragraph', type=str, default='full', choices=['full', 'twoParagraph'],
                        help='CoT段落模式：full=使用完整的stage2_generated_description，twoParagraph=只使用VISUAL_EVIDENCE和REASONING_THINKING两个段落（默认：full）')
    parser.add_argument('--use_mlp', action='store_true', default=True,
                        help='是否使用MLP投影头（默认：True，启用MLP投影）')
    parser.add_argument('--no_mlp', dest='use_mlp', action='store_false',
                        help='禁用MLP投影头（等同于--use_mlp=False）')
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
    
    # 确定checkpoint路径
    checkpoint = args.checkpoint if args.checkpoint else CHECKPOINT
    
    # 如果用户没有通过命令行指定model_path，且checkpoint中有config.json，尝试读取model_path
    # 命令行参数的优先级最高
    if args.model_path is None:
        config_path = os.path.join(checkpoint, "config.json")
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    checkpoint_config = json.load(f)
                    if 'model_path' in checkpoint_config and checkpoint_config['model_path']:
                        # 检查config.json中的路径是否存在
                        config_model_path = checkpoint_config['model_path']
                        if os.path.exists(config_model_path):
                            model_path = config_model_path
                            print(f"📂 从checkpoint config读取model_path: {model_path}")
                        else:
                            print(f"⚠️  警告: checkpoint config中的model_path不存在: {config_model_path}")
                            print(f"   使用默认路径: {model_path}")
            except Exception as e:
                print(f"⚠️  警告: 无法读取checkpoint config: {e}")
    
    print("="*80)
    print("Stage3 Qwen3VLEmbedding (LoRA + MLP, ms-swift): 使用Stage2的CoT数据进行场景图关系预测与Per-Image Recall@50计算")
    print("="*80)
    print(f"\n配置选项:")
    print(f"  模型路径: {model_path}")
    print(f"  Checkpoint (LoRA + MLP): {checkpoint}")
    print(f"  使用图像: {'是' if args.use_image else '否'}")
    if args.use_image:
        print(f"  图像目录: {args.image_dir}")
    print(f"  CoT段落模式: {args.cot_paragraph}")
    print(f"  使用MLP投影: {'是' if args.use_mlp else '否'}")
    print(f"  注意力机制: {_attn_type}")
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
    
    # 数据分片
    print(f"\n📊 数据分片: 将 {total_images} 张图片分配到 {num_gpus} 个GPU")
    if total_images == 0:
        print("❌ 错误: 输入数据为空，无法进行分片")
        return
    if num_gpus == 0:
        print("❌ 错误: 没有可用的GPU，无法进行分片")
        return
    data_shards = []
    images_per_gpu = math.ceil(total_images / num_gpus)
    for i in range(num_gpus):
        start_idx = i * images_per_gpu
        end_idx = min((i + 1) * images_per_gpu, total_images)
        shard = data[start_idx:end_idx]
        data_shards.append(shard)
        print(f"   GPU {i}: {len(shard)} 张图片 (索引 {start_idx}-{end_idx-1})")
        if len(shard) == 0:
            print(f"   ⚠️  警告: GPU {i} 没有分配到任何图片")
    
    # 使用多进程进行多GPU并行推理
    print(f"\n🚀 开始多GPU并行推理（LoRA + MLP，ms-swift）...\n")
    
    manager = Manager()
    predicate_vectors_dict = manager.dict()
    result_queue = Queue()
    progress_queue = Queue()
    
    processes = []
    for gpu_id in range(num_gpus):
        if len(data_shards[gpu_id]) > 0:
            p = Process(
                target=process_data_shard,
                args=(gpu_id, data_shards[gpu_id], model_path, checkpoint,
                      predicate_vectors_dict, cot_map, result_queue, progress_queue,
                      args.use_image, args.image_dir, _attn_type, args.use_mlp)
            )
            p.start()
            processes.append(p)
            print(f"   ✅ 启动GPU {gpu_id}进程")
    
    # 监控进度
    completed_gpus = set()
    progress_messages = {}
    
    def print_progress():
        updated = False
        while not progress_queue.empty():
            try:
                gpu_id, message = progress_queue.get_nowait()
                progress_messages[gpu_id] = message
                updated = True
            except:
                break
        if updated:
            for gpu_id in range(num_gpus):
                if gpu_id in progress_messages:
                    print(f"   {progress_messages[gpu_id]}", flush=True)
    
    print("\n📈 推理进度:")
    all_results = {}
    last_print_time = time.time()
    print_interval = 0.5
    
    while len(completed_gpus) < len(processes):
        current_time = time.time()
        if current_time - last_print_time >= print_interval or not progress_queue.empty():
            print_progress()
            last_print_time = current_time
        
        try:
            result = result_queue.get(timeout=0.1)
            if 'error' in result:
                print(f"\n❌ GPU {result['gpu_id']} 处理失败: {result['error']}", flush=True)
                completed_gpus.add(result['gpu_id'])
            else:
                all_results[result['gpu_id']] = result
                completed_gpus.add(result['gpu_id'])
                print(f"\n   ✅ GPU {result['gpu_id']} 完成", flush=True)
        except:
            pass
    
    print_progress()
    
    for p in processes:
        p.join()
        p.terminate()
    
    print("\n✅ 所有GPU处理完成，正在合并结果...")
    
    # 合并所有GPU的结果
    per_image_candidates = {}
    all_relations_info = []
    total_missing_cot_count = 0
    total_pairs_checked_all = 0
    
    for gpu_id in sorted(all_results.keys()):
        result = all_results[gpu_id]
        if 'error' in result:
            print(f"⚠️  警告: GPU {gpu_id} 的结果包含错误，跳过合并")
            continue
        
        for image_id, candidates in result['per_image_candidates'].items():
            per_image_candidates[image_id] = candidates
        
        if 'missing_cot_count' in result:
            total_missing_cot_count += result['missing_cot_count']
        if 'total_pairs_checked' in result:
            total_pairs_checked_all += result['total_pairs_checked']
    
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
    if total_candidates == 0:
        print("⚠️  警告: 没有生成任何候选预测")
    if total_pairs_checked_all > 0:
        matched_count_all = total_pairs_checked_all - total_missing_cot_count
        match_rate_all = (matched_count_all / total_pairs_checked_all * 100) if total_pairs_checked_all > 0 else 0
        print(f"   CoT匹配统计: {matched_count_all}/{total_pairs_checked_all} 个配对成功匹配（匹配率: {match_rate_all:.1f}%）")
        if total_missing_cot_count > 0:
            print(f"   ⚠️  跳过的样本数（CoT描述为空）: {total_missing_cot_count}")
    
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
    print(f"   无GT的配对对数: {total_pairs - total_gt_pairs}")
    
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
        avg_total_pairs = sum(r.get('total_pairs', 0) for r in recall_results['per_image_results']) / len(recall_results['per_image_results'])
        avg_gt_pairs = sum(r.get('gt_pairs', 0) for r in recall_results['per_image_results']) / len(recall_results['per_image_results'])
        avg_non_gt_pairs = sum(r.get('non_gt_pairs', 0) for r in recall_results['per_image_results']) / len(recall_results['per_image_results'])
        print(f"平均每张图片预测配对对数: {avg_total_pairs:.1f}")
        print(f"平均每张图片有GT的配对对数: {avg_gt_pairs:.1f}")
        print(f"平均每张图片无GT的配对对数: {avg_non_gt_pairs:.1f}")
    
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
    
    # 收集每张图片的Top-100候选结果
    print("\n📦 正在整理每张图片的Top-100候选结果...")
    per_image_top100_candidates = {}
    total_top100_candidates = 0
    
    for image_id, candidates in per_image_candidates.items():
        sorted_candidates = sorted(candidates, key=lambda x: x['similarity'], reverse=True)
        top100 = sorted_candidates[:min(100, len(sorted_candidates))]
        per_image_top100_candidates[image_id] = top100
        total_top100_candidates += len(top100)
    
    print(f"   收集了 {len(per_image_top100_candidates)} 张图片的Top-100候选")
    print(f"   总候选数: {total_top100_candidates}")
    
    # 保存结果
    print(f"\n💾 正在保存结果到: {output_file}")
    output_data = {
        'summary': {
            'evaluation_method': 'per-image-all-pairs-stage3-qwen3vlemb-lora-mlp-swift',
            'framework': 'ms-swift',
            'model_path': model_path,
            'checkpoint': checkpoint,
            'stage2_file': stage2_file,
            'total_images': len(per_image_candidates),
            'total_gt_relations': len(all_relations_info),
            'total_candidates': total_candidates,
            'total_top100_candidates': total_top100_candidates,
            'avg_recall@50': recall_results['avg_recall@k'],
            'mean_recall@50': mean_recall_results['mean_recall@k'],
            'total_recalled_relations': recall_results['total_recalled_relations'],
            'total_gt_relations': recall_results['total_gt_relations'],
            'num_valid_predicates': mean_recall_results['num_valid_predicates'],
            'images_with_insufficient_candidates': recall_results['images_with_insufficient_candidates'],
            'total_pairs': total_pairs,
            'total_gt_pairs': total_gt_pairs,
            'total_non_gt_pairs': total_pairs - total_gt_pairs,
            'avg_pairs_per_image': total_pairs / len(per_image_candidates) if len(per_image_candidates) > 0 else 0,
            'avg_gt_pairs_per_image': total_gt_pairs / len(per_image_candidates) if len(per_image_candidates) > 0 else 0,
            'skipped_samples_missing_cot': total_missing_cot_count,
            'use_image': args.use_image,
            'cot_paragraph': args.cot_paragraph,
            'use_mlp': args.use_mlp,
            'attn_impl': _attn_type
        },
        'per_image_results': recall_results['per_image_results'],
        'mean_recall_per_predicate': mean_recall_results['per_predicate_recall'],
        'all_relations': all_relations_info,
        'per_image_top100_candidates': per_image_top100_candidates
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
        print(f"   配对统计: 总配对{img_result.get('total_pairs', 0)}对, 有GT配对{img_result.get('gt_pairs', 0)}对, 无GT配对{img_result.get('non_gt_pairs', 0)}对")


if __name__ == "__main__":
    # 设置multiprocessing启动方法为'spawn'
    try:
        import multiprocessing
        if multiprocessing.get_start_method(allow_none=True) != 'spawn':
            multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    
    main()

