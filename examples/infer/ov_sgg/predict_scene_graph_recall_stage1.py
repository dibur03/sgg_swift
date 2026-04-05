"""
场景图关系预测 Stage1 - 使用ms-swift框架

此代码基于VLM2Vec版本迁移而来，使用ms-swift框架进行embedding推理。
保留所有数据处理逻辑，仅替换模型加载和推理方式。

运行环境要求：
1. 需要安装ms-swift: pip install ms-swift 或在ms-swift项目根目录运行: pip install -e .
2. 或者设置PYTHONPATH: export PYTHONPATH=/public/home/xiaojw2025/ms-swift:$PYTHONPATH
3. 需要GPU环境和相关依赖：torch, PIL, numpy等

使用示例：
python predict_scene_graph_recall_stage1.py --model_path Qwen/Qwen3-VL-Embedding-2B --num_gpus 2
"""

import json
import torch
from PIL import Image
from tqdm import tqdm
import os
import sys
import warnings
from multiprocessing import Process, Queue, Manager
from queue import Empty as QueueEmpty
import math
import argparse
import numpy as np
import heapq

# 添加ms-swift根目录到Python路径，确保能正确导入swift模块
# 脚本位于 examples/infer/ov_sgg/ 目录下，需要向上三级找到ms-swift根目录
script_dir = os.path.dirname(os.path.abspath(__file__))
ms_swift_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
if ms_swift_root not in sys.path:
    sys.path.insert(0, ms_swift_root)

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
        # Flash Attention 1需要计算能力 >= 7.5 (Turing及以上架构)
        if compute_capability >= 80:
            # 尝试导入flash_attn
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
INPUT_FILE = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json"
OUTPUT_FILE = "/public/home/xiaojw2025/Data/embedding_similarity/qwen3vl_embedding/result_recall_2000_filter_01_norelation_filter_15.json"

# 默认使用的GPU数量（None表示使用所有可用GPU）
NUM_GPUS = None  # 设置为 None 使用所有GPU，或设置为具体数字如 2 表示只使用2个GPU
# no-relation 过滤增强配置（与 SGCLS 对齐）
NO_RELATION_FILTER_RANK = 15  # 排名阈值：若 max(no-relation) > 第 K 名谓词相似度则过滤（0 表示禁用）
NO_RELATION_FILTER_MARGIN = 0.0  # 过滤边际：max(no-relation) > 第K名 + margin 才触发
ENABLE_NO_RELATION_PROTECTION = False  # 是否启用保护层（防止误过滤）
NO_RELATION_PROTECT_NON_BG_MARGIN = 0.0  # 保护边际：若最强非背景谓词接近 no-relation，则保留 pair
NO_RELATION_OBJ_CONF_GUARD = 0.35  # 保护阈值：主体/客体 top1 置信度几何平均高于该值则保留 pair

# Per-Image Top-K Pair Selection 配置
TOP_PAIRS_PER_IMAGE = 0  # 每张图保留"关系置信度"最高的 K 个 pair，0 表示不启用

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

# no relation 负类别的三种 query 模板（[Subj] 和 [Obj] 将替换为实际类别名）
NO_RELATION_QUERY_TEMPLATES = [
    "A subject and a object standing far apart from each other.",
    "A subject and a object co-existing in the background without any interaction.",
    "A subject with no physical contact with the object.",
]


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


def precompute_predicate_vectors(engine, predicates, progress_queue=None, gpu_id=None):
    """
    预计算所有谓词的向量表示（只需要计算一次）
    
    Args:
        engine: TransformersEngine实例
        predicates: 谓词列表
        progress_queue: 进度队列（可选，用于多进程环境）
        gpu_id: GPU ID（可选，用于多进程环境）
    
    Returns:
        predicate_vectors: [num_predicates, hidden_dim] 的tensor
    """
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 开始预计算谓词向量..."))
    
    # 批量构建所有谓词的请求
    infer_requests = []
    for predicate in predicates:
        predicate_text = f"The subject is {predicate} the object"
        infer_requests.append(InferRequest(messages=[{
            'role': 'user',
            'content': predicate_text
        }]))
    
    # 批量推理（禁用 tqdm，避免多进程下进度条刷屏）
    resp_list = engine.infer(infer_requests, use_tqdm=False)
    
    # 提取embedding
    predicate_vectors = []
    for resp in resp_list:
        embedding = torch.tensor(resp.data[0].embedding)
        predicate_vectors.append(embedding.unsqueeze(0))  # 添加batch维度
    
    # 堆叠成一个tensor: [num_predicates, hidden_dim]
    predicate_vectors = torch.cat(predicate_vectors, dim=0)
    
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 谓词向量预计算完成，shape: {predicate_vectors.shape}"))
    
    return predicate_vectors


def precompute_no_relation_embeddings(engine, progress_queue=None, gpu_id=None):
    """
    预计算 3 个 no-relation query 的 embedding（文本相同，对所有 pair 复用，避免重复推理）
    返回 [3, hidden_dim] 的 tensor
    """
    no_relation_requests = [
        InferRequest(messages=[{'role': 'user', 'content': t}]) for t in NO_RELATION_QUERY_TEMPLATES
    ]
    no_relation_resps = engine.infer(no_relation_requests, use_tqdm=False)
    embeddings = torch.cat([
        torch.tensor(r.data[0].embedding).unsqueeze(0) for r in no_relation_resps
    ], dim=0)
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: no-relation 向量预计算完成，shape: {embeddings.shape}"))
    return embeddings


def predict_relation(engine, image_obj, subject_obj, object_obj,
                     original_width, original_height, predicate_vectors=None, no_relation_embeddings=None):
    """
    预测关系，使用预计算的谓词向量

    Args:
        engine: TransformersEngine实例
        image_obj: PIL Image对象（而不是路径），避免重复IO
        predicate_vectors: 预计算的谓词向量 [num_predicates, hidden_dim]，如果为None则实时计算
        no_relation_embeddings: 预计算的 no-relation 向量 [3, hidden_dim]，若提供则复用，避免重复推理
    """
    # 构建subject和object的特殊token
    subj_bbox_token = format_bbox_as_special_token(
        subject_obj['bbox'], True, original_width, original_height
    )
    obj_bbox_token = format_bbox_as_special_token(
        object_obj['bbox'], True, original_width, original_height
    )

    # 构建query文本（与 SGCLS stage1_sgcls_adapter 一致，PredCls 使用 GT 类别名）
    subj_ref = format_object_with_ref(subject_obj['class_name'])
    obj_ref = format_object_with_ref(object_obj['class_name'])
    query_text = (
        f"In the given image, the subject {subj_ref} is located at {subj_bbox_token}, "
        f"the object {obj_ref} is located at {obj_bbox_token}. "
        f"Please describe the predicate relationship between the subject and the object "
        f"Focus strictly on visual evidence such as physical contact, active engagement, or explicit spatial framing. "
        f"Based on this evidence, provide the most accurate predicate connecting them.Output as the *** subject is predicate the object *** format. "
        f"If they are independent objects lacking any clear visual connection,or the subject and the object are unlikely to be related,your output must be 'no interaction' or 'no relation'."
    )

    # 构建推理请求
    infer_request = InferRequest(
        messages=[{
            'role': 'user',
            'content': query_text
        }],
        images=[image_obj]  # 传入PIL Image对象
    )

    # 执行推理（禁用 tqdm）
    resp_list = engine.infer([infer_request], use_tqdm=False)
    qry_embedding = torch.tensor(resp_list[0].data[0].embedding)

    # 计算与所有谓词的相似度（向量化，保持数据在GPU）
    predicate_scores = _compute_predicate_scores_vectorized(qry_embedding, predicate_vectors)

    # no relation：使用预计算的embedding（向量化计算）
    max_no_relation_similarity = _compute_no_relation_score(qry_embedding, no_relation_embeddings)

    return predicate_scores, max_no_relation_similarity


def _compute_predicate_scores_vectorized(qry_embedding, predicate_vectors):
    """
    向量化计算所有谓词的相似度

    Args:
        qry_embedding: 查询向量 [hidden_dim]
        predicate_vectors: 预计算的谓词向量 [num_predicates, hidden_dim]

    Returns:
        list: 每个谓词的相似度分数
    """
    if predicate_vectors is None:
        return None

    # 确保数据在GPU上，避免CPU/GPU传输
    device = predicate_vectors.device
    if qry_embedding.device != device:
        qry_embedding = qry_embedding.to(device)

    # 向量化计算所有相似度: [num_predicates] = sum([hidden_dim] * [num_predicates, hidden_dim], dim=1)
    all_similarities = (qry_embedding.unsqueeze(0) * predicate_vectors).sum(dim=1)

    # 转换为列表格式，保持与原函数输出一致
    predicate_scores = [
        {'predicate': PREDICATES[i], 'similarity': all_similarities[i].item()}
        for i in range(len(PREDICATES))
    ]
    return predicate_scores


def _compute_no_relation_score(qry_embedding, no_relation_embeddings):
    """
    向量化计算 no-relation 的最大相似度

    Args:
        qry_embedding: 查询向量 [hidden_dim]
        no_relation_embeddings: 预计算的 no-relation 向量 [3, hidden_dim]

    Returns:
        float: 最大相似度
    """
    if no_relation_embeddings is None:
        return 0.0

    # 确保数据在GPU上
    device = no_relation_embeddings.device
    if qry_embedding.device != device:
        qry_embedding = qry_embedding.to(device)

    # 向量化计算: [3] = sum([1, hidden_dim] * [3, hidden_dim], dim=1)
    no_relation_similarities = (qry_embedding.unsqueeze(0) * no_relation_embeddings).sum(dim=1)
    return no_relation_similarities.max().item()


def should_filter_no_relation_pair(
    predicate_scores,
    max_no_relation_similarity,
    subject_top1_score,
    object_top1_score
):
    """
    no-relation 过滤判定：

    基础规则（与 SGCLS 参考实现一致）：
      max(no-relation) > 第K名谓词相似度 + margin → 过滤

    可选保护层（ENABLE_NO_RELATION_PROTECTION=True 时启用）：
      - 非背景保护：若最强非背景谓词接近 no-relation，则不滤
      - 物体置信保护：若物体 top1 置信度高，则不滤

    Args:
        predicate_scores: list of {'predicate': str, 'similarity': float}
        max_no_relation_similarity: no-relation 最大相似度
        subject_top1_score: 主体 top1 置信度 (PredCls 用 1.0)
        object_top1_score: 客体 top1 置信度 (PredCls 用 1.0)

    Returns:
        (bool, dict): (是否应过滤, {'raw_trigger': bool, 'protected_by_non_bg': bool, 'protected_by_obj_conf': bool})
    """
    if NO_RELATION_FILTER_RANK <= 0:
        return False, {
            'raw_trigger': False,
            'protected_by_non_bg': False,
            'protected_by_obj_conf': False,
        }

    top_k_similarities = sorted(
        [p['similarity'] for p in predicate_scores],
        reverse=True
    )[:NO_RELATION_FILTER_RANK]
    if len(top_k_similarities) < NO_RELATION_FILTER_RANK:
        return False, {
            'raw_trigger': False,
            'protected_by_non_bg': False,
            'protected_by_obj_conf': False,
        }

    kth_similarity = top_k_similarities[-1]
    raw_trigger = max_no_relation_similarity > (kth_similarity + NO_RELATION_FILTER_MARGIN)

    protected_by_non_bg = False
    protected_by_obj_conf = False

    if ENABLE_NO_RELATION_PROTECTION and raw_trigger:
        non_bg_similarities = [p['similarity'] for p in predicate_scores if p['predicate'] != 'no relation']
        top_non_bg_similarity = max(non_bg_similarities) if non_bg_similarities else float('-inf')
        protected_by_non_bg = top_non_bg_similarity >= (max_no_relation_similarity - NO_RELATION_PROTECT_NON_BG_MARGIN)

        safe_subject_score = max(float(subject_top1_score), 0.0)
        safe_object_score = max(float(object_top1_score), 0.0)
        pair_obj_conf = math.sqrt(safe_subject_score * safe_object_score)
        protected_by_obj_conf = pair_obj_conf >= NO_RELATION_OBJ_CONF_GUARD

    should_filter = raw_trigger and (not protected_by_non_bg) and (not protected_by_obj_conf)
    return should_filter, {
        'raw_trigger': raw_trigger,
        'protected_by_non_bg': protected_by_non_bg,
        'protected_by_obj_conf': protected_by_obj_conf,
    }


def predict_relations_sequential(engine, image_obj, pairs_to_predict,
                                 original_width, original_height,
                                 predicate_vectors=None, no_relation_embeddings=None):
    """
    逐条预测多个物体对的关系（稳定可靠，逐一调用推理引擎）

    Args:
        engine: TransformersEngine实例
        image_obj: PIL Image对象
        pairs_to_predict: 列表，每个元素为 (subject_id, object_id, subject_obj, object_obj)
        original_width, original_height: 原始图像尺寸
        predicate_vectors: 预计算的谓词向量 [num_predicates, hidden_dim]
        no_relation_embeddings: 预计算的 no-relation 向量 [3, hidden_dim]

    Returns:
        list: 每个物体对的预测结果 [(subject_id, object_id, predicate_scores, max_no_relation_similarity), ...]
    """
    results = []

    for subject_id, object_id, subject_obj, object_obj in pairs_to_predict:
        predicate_scores, max_no_relation_similarity = predict_relation(
            engine, image_obj, subject_obj, object_obj,
            original_width, original_height,
            predicate_vectors=predicate_vectors,
            no_relation_embeddings=no_relation_embeddings
        )
        results.append((subject_id, object_id, predicate_scores, max_no_relation_similarity))

    return results


def calculate_recall_at_k_per_image(image_candidate_predictions, k=50):
    """
    计算单张图片的recall@k
    现在支持所有物体两两配对的预测结果
    
    修改：先过滤no relation，再取top-k（与evaluate_results.py对齐）
    """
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
    actual_k = min(k, len(predictions_sorted))  # 如果候选数不足k，取全部
    top_k_predictions = predictions_sorted[:actual_k]
    
    # 第三步：在top-k中，只对GT关系对进行评估，统计召回的关系（去重）
    recalled_relations = set()
    for pred in top_k_predictions:
        # 只统计GT关系对中预测正确的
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
        'actual_k': actual_k,  # 实际取的数量（过滤no relation后）
        'recalled_relations': len(recalled_relations),
        'total_gt_relations': total_gt_relations,
        'total_candidates': len(image_candidate_predictions),
        'top_k_candidates': len(top_k_predictions),
        'total_pairs': total_pairs,  # 总预测对数
        'gt_pairs': gt_pairs,  # 有GT的配对对数
        'non_gt_pairs': total_pairs - gt_pairs  # 无GT的配对对数
    }


def calculate_mean_recall_per_predicate(per_image_candidates, predicates, k=50):
    """
    计算每个谓词类别的mean recall@50
    
    Args:
        per_image_candidates: dict, key为image_id, value为该图片的所有候选预测列表
        predicates: 所有谓词类别列表
        k: top-k
    
    Returns:
        dict: 每个谓词的recall和整体mean recall
    
    修改：先过滤no relation，再取top-k（与evaluate_results.py对齐）
    """
    # 初始化每个谓词的统计
    predicate_stats = {pred: {'hit': 0, 'total': 0} for pred in predicates}
    
    for image_id, candidates in per_image_candidates.items():
        # 获取该图片中所有GT关系（只统计relation_idx >= 0的，排除-1）
        gt_relations = set()
        for cand in candidates:
            if cand['relation_idx'] >= 0:
                gt_relations.add(cand['relation_idx'])
        
        # 第一步：过滤掉no relation的预测（从所有候选中）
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
                continue  # 跳过没有GT的配对
                
            gt_pred = cand['gt_predicate']
            relation_idx = cand['relation_idx']
            
            # 统计GT（每个关系只算一次）
            if relation_idx not in gt_predicates_in_image:
                gt_predicates_in_image[relation_idx] = gt_pred
                predicate_stats[gt_pred]['total'] += 1
        
        # 第三步：在top-k中，只对GT关系对进行评估，统计召回的谓词
        for cand in top_k_predictions:
            # 只统计GT关系对中预测正确的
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


def split_data_shard(data_shard, num_workers):
    """
    将数据分片进一步分割成多个worker的数据块
    
    Args:
        data_shard: 数据分片（图片列表）
        num_workers: worker数量
    
    Returns:
        list: 分割后的数据块列表
    """
    if num_workers <= 1:
        return [data_shard]
    
    total = len(data_shard)
    if total == 0:
        return [[] for _ in range(num_workers)]
    
    chunk_size = math.ceil(total / num_workers)
    chunks = []
    
    for i in range(num_workers):
        start = i * chunk_size
        end = min(start + chunk_size, total)
        if start < total:
            chunks.append(data_shard[start:end])
        else:
            chunks.append([])
    
    return chunks


def process_data_shard(gpu_id, data_shard, model_path, attn_impl, predicate_vectors_dict,
                       result_queue, progress_queue, filtered_pairs_dict=None, worker_id=None,
                       enable_no_relation_filter=True, no_relation_filter_rank=10, top_pairs_per_image=30):
    """
    在指定GPU上处理数据分片（支持多worker）
    
    Args:
        gpu_id: GPU ID (0, 1, 2, ...)
        data_shard: 该GPU要处理的数据分片（图片列表）
        model_path: 模型路径
        attn_impl: 注意力实现方式
        predicate_vectors_dict: 共享的谓词向量字典（通过Manager创建）
        result_queue: 结果队列
        progress_queue: 进度队列
        filtered_pairs_dict: 过滤后的物体对字典，key为image_id，value为过滤后的物体对列表 [[subject_id, object_id], ...]
        worker_id: Worker ID (0, 1, 2, ...)，如果为None则表示单worker模式
    """
    device = f'cuda:{gpu_id}'
    torch.cuda.set_device(gpu_id)
    
    # 构建worker标识符（用于日志输出）
    worker_str = f"Worker{worker_id}" if worker_id is not None else ""
    gpu_worker_str = f"GPU{gpu_id}" + (f" {worker_str}" if worker_id is not None else "")
    
    try:
        # 加载模型（每个进程独立加载）
        print(f"[{gpu_worker_str}] 开始加载模型...", flush=True)
        progress_queue.put((gpu_id, f"{gpu_worker_str}: 开始加载模型..."))

        # 使用ms-swift的TransformersEngine加载模型
        engine = TransformersEngine(
            model_path,
            task_type='embedding',
            torch_dtype=torch.float16,
            attn_impl=attn_impl,
            device_map={'': gpu_id}  # 指定GPU
        )
        print(f"[{gpu_worker_str}] 模型加载完成，开始预计算谓词向量（首次推理需预热，约1-2分钟）...", flush=True)
        progress_queue.put((gpu_id, f"{gpu_worker_str}: 模型加载完成，预计算谓词向量中..."))

        # 获取或预计算谓词向量
        # 使用gpu_id和worker_id的组合作为key，确保每个worker独立计算（避免竞争）
        predicate_key = f"{gpu_id}_worker{worker_id}" if worker_id is not None else str(gpu_id)

        no_rel_key = predicate_key + "_no_rel"
        if predicate_key not in predicate_vectors_dict:
            # 如果该worker还没有谓词向量，则预计算
            predicate_vectors = precompute_predicate_vectors(
                engine, PREDICATES,
                progress_queue=progress_queue, gpu_id=gpu_id
            )
            predicate_vectors_dict[predicate_key] = predicate_vectors.cpu()  # 保存到CPU以便共享
            # 预计算 no-relation 向量（3 个 query 对所有 pair 相同，可复用，避免重复推理）
            no_relation_emb = precompute_no_relation_embeddings(
                engine, progress_queue=progress_queue, gpu_id=gpu_id
            )
            predicate_vectors_dict[no_rel_key] = no_relation_emb.cpu()
            print(f"[{gpu_worker_str}] 谓词向量预计算完成，开始处理图片...", flush=True)
        else:
            # 使用共享的谓词向量（需要移回GPU）
            predicate_vectors = predicate_vectors_dict[predicate_key]
            print(f"[{gpu_worker_str}] 使用共享谓词向量，开始处理图片...", flush=True)
            progress_queue.put((gpu_id, f"{gpu_worker_str}: 使用共享谓词向量，开始处理图片..."))
        no_relation_embeddings = predicate_vectors_dict.get(no_rel_key)

        # 确保谓词向量在GPU上（向量化计算需要）
        if predicate_vectors is not None:
            predicate_vectors = predicate_vectors.to(device)
        if no_relation_embeddings is not None:
            no_relation_embeddings = no_relation_embeddings.to(device)
        
        # 处理该GPU的数据分片
        per_image_candidates = {}
        all_relations_info = []
        per_image_filter_stats = {}  # 存储每张图片的过滤统计信息
        pairs_filtered_total = 0
        pairs_filtered_no_gt = 0
        pairs_filtered_with_gt = 0
        pairs_trigger_raw_filter = 0
        pairs_protected_non_bg = 0
        pairs_protected_obj_conf = 0
        # Per-image top-K pair selection 统计
        topk_filtered_total = 0
        topk_filtered_with_gt = 0
        topk_filtered_no_gt = 0
        processed_images = 0
        total_images = len(data_shard)
        
        # 发送开始处理的消息
        progress_queue.put((gpu_id, f"{gpu_worker_str}: 开始处理 {total_images} 张图片"))
        
        for img_idx, img_data in enumerate(data_shard):
            image_id = img_data['image_id']
            image_path = img_data['image_path']
            objects = img_data['objects']
            relations = img_data['relations']
            
            # 检查图像是否存在
            if not os.path.exists(image_path):
                progress_queue.put((gpu_id, f"⚠️  {gpu_worker_str}: 图像不存在 {image_path}"))
                continue
            
            # ✅ 关键优化：只打开一次图片，后续复用（避免重复IO）
            with Image.open(image_path) as img:
                # 复制图片对象（因为with语句退出后会关闭文件）
                # 使用numpy数组转换方式，兼容性更好
                image_array = np.array(img)
                image_obj = Image.fromarray(image_array)
                original_width, original_height = img.size
            
            # 创建物体ID到物体信息的映射
            obj_dict = {obj['id']: obj for obj in objects}
            
            # 初始化该图片的候选列表
            image_candidates = []
            image_relation_idx = 0
            
            # 创建GT关系映射
            gt_relations_map = {}
            for relation in relations:
                subject_id = relation['subject_id']
                object_id = relation['object_id']
                gt_predicate = relation['predicate']
                if (subject_id, object_id) not in gt_relations_map:
                    gt_relations_map[(subject_id, object_id)] = []
                gt_relations_map[(subject_id, object_id)].append(gt_predicate)
            
            # 从预过滤结果中获取过滤后的物体对
            filtered_pairs_set = None
            filter_stats = None
            gt_recall_stats = None

            # 兼容 JSON 键类型：filtered_pairs_dict 的 key 可能为 str 或 int
            def _resolve_filtered_key(k):
                if k in filtered_pairs_dict:
                    return filtered_pairs_dict[k]
                sk = str(k)
                if sk in filtered_pairs_dict:
                    return filtered_pairs_dict[sk]
                if isinstance(k, str) and k.isdigit() and int(k) in filtered_pairs_dict:
                    return filtered_pairs_dict[int(k)]
                return None

            filtered_pairs_data = _resolve_filtered_key(image_id) if filtered_pairs_dict is not None else None
            if filtered_pairs_data is not None:
                filtered_pairs_list = filtered_pairs_data.get('filtered_pairs', [])
                # 转换为集合以便快速查找
                filtered_pairs_set = {(pair[0], pair[1]) for pair in filtered_pairs_list}
                
                # 获取统计信息（如果存在）
                filter_stats = filtered_pairs_data.get('statistics')
                gt_recall_stats = filtered_pairs_data.get('gt_recall_statistics')
                
                if progress_queue is not None and filter_stats:
                    progress_queue.put((gpu_id, f"{gpu_worker_str}: 图片{image_id} - 使用预过滤结果，保留 {filter_stats.get('kept_pairs', len(filtered_pairs_set))} 对物体对"))
            
            # ✅ 收集所有需要预测的物体对（优化：先收集再批量推理）
            pairs_to_predict = []

            if filtered_pairs_set is not None:
                # 使用预过滤结果
                for subject_id, object_id in filtered_pairs_set:
                    subject_obj = obj_dict[subject_id]
                    object_obj = obj_dict[object_id]
                    pairs_to_predict.append((subject_id, object_id, subject_obj, object_obj))
            else:
                # 未启用过滤时，使用双重循环收集所有物体对
                object_ids = list(obj_dict.keys())
                for i, subject_id in enumerate(object_ids):
                    for j, object_id in enumerate(object_ids):
                        if i == j:
                            continue
                        subject_obj = obj_dict[subject_id]
                        object_obj = obj_dict[object_id]
                        pairs_to_predict.append((subject_id, object_id, subject_obj, object_obj))

            # ✅ 逐条推理所有物体对（稳定可靠）
            pair_results = predict_relations_sequential(
                engine, image_obj, pairs_to_predict,
                original_width, original_height,
                predicate_vectors=predicate_vectors,
                no_relation_embeddings=no_relation_embeddings
            )

            # Per-image pair confidence map（用于 top-K pair selection）
            pair_confidence_map = {}  # (subject_id, object_id) -> confidence score

            # 处理推理结果
            for subject_id, object_id, predicate_scores, max_no_relation_similarity in pair_results:
                subject_obj = obj_dict[subject_id]
                object_obj = obj_dict[object_id]

                # 判断该配对是否有GT关系
                has_gt = (subject_id, object_id) in gt_relations_map
                gt_predicates = gt_relations_map.get((subject_id, object_id), [])

                # no-relation 过滤：使用增强版 should_filter_no_relation_pair
                if enable_no_relation_filter:
                    # PredCls 使用 GT 物体，物体置信度固定为 1.0
                    should_filter, filter_meta = should_filter_no_relation_pair(
                        predicate_scores=predicate_scores,
                        max_no_relation_similarity=max_no_relation_similarity,
                        subject_top1_score=1.0,
                        object_top1_score=1.0
                    )

                    # 统计保护层信息
                    if filter_meta.get('raw_trigger', False):
                        pairs_trigger_raw_filter += 1
                    if (not should_filter) and filter_meta.get('protected_by_non_bg', False):
                        pairs_protected_non_bg += 1
                    if (not should_filter) and filter_meta.get('protected_by_obj_conf', False):
                        pairs_protected_obj_conf += 1

                    if should_filter:
                        pairs_filtered_total += 1
                        if has_gt:
                            pairs_filtered_with_gt += 1
                        else:
                            pairs_filtered_no_gt += 1
                        continue  # 过滤掉该 pair

                # 记录 pair 关系置信度：max(谓词相似度) - max(no-relation相似度)
                top1_pred_sim = max(p['similarity'] for p in predicate_scores)
                pair_confidence_map[(subject_id, object_id)] = top1_pred_sim - max_no_relation_similarity

                # 记录关系信息
                if has_gt:
                    for gt_predicate in gt_predicates:
                        all_relations_info.append({
                            'relation_idx': -1,  # 将在主进程重新分配
                            'image_id': image_id,
                            'image_relation_idx': image_relation_idx,
                            'subject_id': subject_id,
                            'object_id': object_id,
                            'subject': subject_obj['class_name'],
                            'object': object_obj['class_name'],
                            'gt_predicate': gt_predicate
                        })
                        image_relation_idx += 1

                # 将该配对的50个谓词候选加入候选池
                relation_idx_start = image_relation_idx - len(gt_predicates) if has_gt else -1

                for pred_score in predicate_scores:
                    is_correct = False
                    if has_gt and pred_score['predicate'] in gt_predicates:
                        is_correct = True

                    # 如果预测正确，找到对应的关系索引
                    relation_idx = -1
                    if is_correct and has_gt:
                        for idx, gt_pred in enumerate(gt_predicates):
                            if gt_pred == pred_score['predicate']:
                                relation_idx = relation_idx_start + idx
                                break

                    image_candidates.append({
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
                    })

            # Per-Image Top-K Pair Selection：按关系置信度竞争筛选
            if top_pairs_per_image > 0 and len(pair_confidence_map) > top_pairs_per_image:
                sorted_pairs = sorted(pair_confidence_map.items(), key=lambda x: x[1], reverse=True)
                kept_pairs = set(p[0] for p in sorted_pairs[:top_pairs_per_image])
                removed_pairs = set(pair_confidence_map.keys()) - kept_pairs

                for rp in removed_pairs:
                    topk_filtered_total += 1
                    if rp in gt_relations_map:
                        topk_filtered_with_gt += 1
                    else:
                        topk_filtered_no_gt += 1

                image_candidates = [c for c in image_candidates if (c['subject_id'], c['object_id']) in kept_pairs]

                # 重建 all_relations_info（移除被过滤 pair 的 GT 信息）
                all_relations_info = [r for r in all_relations_info
                                      if r['image_id'] != image_id or (r['subject_id'], r['object_id']) in kept_pairs]

                # 更新 image_relation_idx 计数（需要重新计算）
                image_relation_idx = sum(1 for r in all_relations_info if r['image_id'] == image_id)

                # 重新计算 relation_idx_start 用于后续候选
                for idx, cand in enumerate(image_candidates):
                    if cand['has_gt']:
                        cand['image_relation_idx'] = gt_predicates.index(cand['gt_predicate']) if cand['gt_predicate'] in gt_predicates else 0

            per_image_candidates[image_id] = image_candidates
            
            # 记录过滤统计信息（如果提供了预过滤结果）
            if filter_stats is not None:
                per_image_filter_stats[image_id] = {
                    'filter_statistics': filter_stats,
                    'gt_recall_statistics': gt_recall_stats
                }
            
            processed_images += 1
            
            # 更新进度（每张图片都更新，确保实时显示百分比）
            progress_queue.put((gpu_id, f"{gpu_worker_str}: 已处理 {processed_images}/{total_images} 张图片 ({processed_images*100//total_images}%)"))
        
        # 将结果放入队列
        result_queue.put({
            'gpu_id': gpu_id,
            'worker_id': worker_id,
            'per_image_candidates': per_image_candidates,
            'all_relations_info': all_relations_info,
            'per_image_filter_stats': per_image_filter_stats,
            'no_relation_filter_stats': {
                'pairs_filtered_total': pairs_filtered_total,
                'pairs_filtered_no_gt': pairs_filtered_no_gt,
                'pairs_filtered_with_gt': pairs_filtered_with_gt,
                'pairs_trigger_raw_filter': pairs_trigger_raw_filter,
                'pairs_protected_non_bg': pairs_protected_non_bg,
                'pairs_protected_obj_conf': pairs_protected_obj_conf,
            },
            'topk_filter_stats': {
                'topk_filtered_total': topk_filtered_total,
                'topk_filtered_with_gt': topk_filtered_with_gt,
                'topk_filtered_no_gt': topk_filtered_no_gt,
            }
        })
        
        progress_queue.put((gpu_id, f"✅ {gpu_worker_str}: 完成处理 {processed_images} 张图片"))
        
    except Exception as e:
        import traceback
        error_msg = f"{gpu_worker_str}处理失败: {str(e)}\n{traceback.format_exc()}"
        result_queue.put({
            'gpu_id': gpu_id,
            'worker_id': worker_id,
            'error': error_msg
        })
        progress_queue.put((gpu_id, f"❌ {error_msg}"))


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='场景图关系预测与Per-Image Recall@50计算 (ms-swift版本)')
    parser.add_argument('--num_gpus', type=int, default=None,
                        help='指定使用的GPU数量（默认：使用所有可用GPU，或从NUM_GPUS环境变量/配置变量读取）')
    parser.add_argument('--input_file', type=str, default=None,
                        help='输入文件路径（默认：使用配置文件中的INPUT_FILE）')
    parser.add_argument('--output_file', type=str, default=None,
                        help='输出文件路径（默认：使用配置文件中的OUTPUT_FILE）')
    parser.add_argument('--filtered_pairs_file', type=str, default="/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/filtered_pairs_2000_01.json",
                        help='预过滤结果文件路径（JSON格式），如果提供则只对过滤后的物体对进行推理')
    parser.add_argument('--disable_distance_filter', action='store_true',
                        help='禁用距离过滤，即使提供了 filtered_pairs_file 也使用所有 N×(N-1) 配对')
    parser.add_argument('--workers_per_gpu', type=int, default=2,
                        help='每个GPU上的worker数量（默认1，即单worker模式）')
    parser.add_argument('--model_path', type=str, default='/inspurfs/group/hexm/ov_sgg/models/Qwen3-VL-Embedding-2B',
                        help='模型路径（默认：Qwen/Qwen3-VL-Embedding-2B）')
    parser.add_argument('--disable_no_relation_filter', action='store_true',
                        help='禁用 no-relation 过滤，保留所有 pair（用于对照实验）')
    parser.add_argument('--no_relation_filter_rank', type=int, default=15,
                        help='no-relation 过滤的排名阈值：若 max(no-relation相似度) > 第 K 名谓词相似度则过滤（默认 10）')
    parser.add_argument('--no_relation_filter_margin', type=float, default=0.0,
                        help='no-relation 过滤边际：max(no-relation) > 第K名 + margin 才触发过滤（默认 0.0）')
    parser.add_argument('--enable_no_relation_protection', action='store_true',
                        help='启用 no-relation 保护层，防止误过滤有 GT 的 pair')
    parser.add_argument('--no_relation_protect_non_bg_margin', type=float, default=0.0,
                        help='保护层边际：若最强非背景谓词接近 no-relation，则保留 pair（默认 0.0）')
    parser.add_argument('--no_relation_obj_conf_guard', type=float, default=0.35,
                        help='保护层物体置信阈值：主体/客体 top1 置信度几何平均高于该值则保留 pair（默认 0.35）')
    parser.add_argument('--top_pairs_per_image', type=int, default=30,
                        help='每张图保留关系置信度最高的 K 个 pair，0 表示不启用（默认 30）')
    args = parser.parse_args()
    
    # 确定使用的GPU数量（优先级：命令行参数 > 环境变量 > 配置变量 > 所有GPU）
    num_gpus_to_use = args.num_gpus
    if num_gpus_to_use is None:
        num_gpus_to_use = os.environ.get('NUM_GPUS')
        if num_gpus_to_use is not None:
            num_gpus_to_use = int(num_gpus_to_use)
        else:
            num_gpus_to_use = NUM_GPUS
    
    # 确定输入输出文件
    input_file = args.input_file if args.input_file else INPUT_FILE
    output_file = args.output_file if args.output_file else OUTPUT_FILE
    
    # 更新全局过滤配置
    global NO_RELATION_FILTER_RANK, NO_RELATION_FILTER_MARGIN, ENABLE_NO_RELATION_PROTECTION
    global NO_RELATION_PROTECT_NON_BG_MARGIN, NO_RELATION_OBJ_CONF_GUARD, TOP_PAIRS_PER_IMAGE

    if args.disable_no_relation_filter:
        NO_RELATION_FILTER_RANK = 0
    else:
        NO_RELATION_FILTER_RANK = args.no_relation_filter_rank
        NO_RELATION_FILTER_MARGIN = args.no_relation_filter_margin
        ENABLE_NO_RELATION_PROTECTION = args.enable_no_relation_protection
        if ENABLE_NO_RELATION_PROTECTION:
            NO_RELATION_PROTECT_NON_BG_MARGIN = args.no_relation_protect_non_bg_margin
            NO_RELATION_OBJ_CONF_GUARD = args.no_relation_obj_conf_guard

    TOP_PAIRS_PER_IMAGE = args.top_pairs_per_image

    print("="*80)
    print("场景图关系预测与Per-Image Recall@50计算 (ms-swift框架)")
    if args.disable_no_relation_filter:
        print("   [实验模式] 已禁用 no-relation 过滤")
    else:
        print(f"   no-relation 过滤排名阈值: {args.no_relation_filter_rank}")
        print(f"   no-relation 过滤边际: {args.no_relation_filter_margin}")
        if args.enable_no_relation_protection:
            print(f"   [启用保护层] 非背景保护边际: {args.no_relation_protect_non_bg_margin}")
            print(f"   [启用保护层] 物体置信保护阈值: {args.no_relation_obj_conf_guard}")
    if args.top_pairs_per_image > 0:
        print(f"   每图 top pair 数: {args.top_pairs_per_image}")
    else:
        print("   [实验模式] 已禁用 per-image top-K pair 选择")
    print("="*80)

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
    
    # 加载数据
    print(f"\n📖 正在加载数据: {input_file}")
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    total_images = len(data)
    total_relations = sum(len(img['relations']) for img in data)
    print(f"   加载了 {total_images} 张图片，共 {total_relations} 个关系")
    
    # 加载预过滤结果（如果提供且未禁用）
    filtered_pairs_dict = None
    if args.filtered_pairs_file and not args.disable_distance_filter:
        print(f"\n📖 正在加载预过滤结果: {args.filtered_pairs_file}")
        if not os.path.exists(args.filtered_pairs_file):
            print(f"⚠️  警告: 过滤结果文件不存在: {args.filtered_pairs_file}")
            print("    将使用所有物体对进行推理")
        else:
            with open(args.filtered_pairs_file, 'r', encoding='utf-8') as f:
                filter_data = json.load(f)

            # 提取过滤结果字典
            if 'filtered_results' in filter_data:
                filtered_pairs_dict = filter_data['filtered_results']
                print(f"   加载了 {len(filtered_pairs_dict)} 张图片的过滤结果")

                # 显示汇总统计
                if 'summary' in filter_data:
                    summary = filter_data['summary']
                    print(f"   总物体对数: {summary.get('total_pairs', 'N/A')}")
                    print(f"   保留物体对数: {summary.get('total_kept_pairs', 'N/A')}")
                    print(f"   整体保留率: {summary.get('overall_keep_ratio', 0)*100:.2f}%")
            else:
                print("⚠️  警告: 过滤结果文件格式不正确，将使用所有物体对")
    elif args.disable_distance_filter:
        print(f"\n🔍 距离过滤已禁用 (--disable_distance_filter)，将使用所有 N×(N-1) 配对")
    else:
        print(f"\n🔍 未提供预过滤结果文件，将使用所有物体对")
    
    # 准备模型参数
    model_path = args.model_path
    print(f"\n🤖 模型路径: {model_path}")
    print(f"   注意力机制: {_attn_type}")
    
    # 数据分片：将数据均匀分配到各个GPU
    print(f"\n📊 数据分片: 将 {total_images} 张图片分配到 {num_gpus} 个GPU")
    data_shards = []
    images_per_gpu = math.ceil(total_images / num_gpus)
    for i in range(num_gpus):
        start_idx = i * images_per_gpu
        end_idx = min((i + 1) * images_per_gpu, total_images)
        shard = data[start_idx:end_idx]
        data_shards.append(shard)
        print(f"   GPU {i}: {len(shard)} 张图片 (索引 {start_idx}-{end_idx-1})")
    
    # 如果每GPU有多个worker，需要进一步分割数据
    workers_per_gpu = args.workers_per_gpu
    total_workers = num_gpus * workers_per_gpu
    
    if workers_per_gpu > 1:
        print(f"\n📊 Worker分片: 每个GPU将使用 {workers_per_gpu} 个worker并行处理")
        print(f"   总worker数: {total_workers}")
    
    # 使用多进程进行多GPU并行推理
    print(f"\n🚀 开始多GPU并行推理 ({num_gpus} 个GPU, 每GPU {workers_per_gpu} 个worker)...\n")
    
    # 创建共享字典和队列
    manager = Manager()
    predicate_vectors_dict = manager.dict()  # 共享的谓词向量字典
    # 将过滤结果字典转换为Manager.dict以便在进程间共享
    if filtered_pairs_dict is not None:
        shared_filtered_pairs_dict = manager.dict(filtered_pairs_dict)
    else:
        shared_filtered_pairs_dict = None
    # 使用 Manager().Queue() 替代普通 Queue，避免缓冲区大小限制导致的阻塞
    result_queue = manager.Queue()  # 结果队列
    progress_queue = manager.Queue()  # 进度队列
    
    # 准备worker任务列表
    worker_tasks = []
    for gpu_id in range(num_gpus):
        if len(data_shards[gpu_id]) > 0:
            if workers_per_gpu > 1:
                # 将GPU的数据分片进一步分割给多个worker
                worker_shards = split_data_shard(data_shards[gpu_id], workers_per_gpu)
                for worker_id in range(workers_per_gpu):
                    if len(worker_shards[worker_id]) > 0:
                        worker_tasks.append((gpu_id, worker_id, worker_shards[worker_id]))
            else:
                # 单worker模式
                worker_tasks.append((gpu_id, None, data_shards[gpu_id]))
    
    # 启动多个进程
    processes = []
    for gpu_id, worker_id, worker_shard in worker_tasks:
        p = Process(
            target=process_data_shard,
            args=(gpu_id, worker_shard, model_path, _attn_type,
                  predicate_vectors_dict, result_queue, progress_queue,
                  shared_filtered_pairs_dict, worker_id,
                  not args.disable_no_relation_filter, args.no_relation_filter_rank,
                  args.top_pairs_per_image)
        )
        p.start()
        processes.append(p)
        if worker_id is not None:
            print(f"   ✅ 启动GPU {gpu_id} Worker {worker_id}进程 (处理 {len(worker_shard)} 张图片)")
        else:
            print(f"   ✅ 启动GPU {gpu_id}进程 (处理 {len(worker_shard)} 张图片)")
    
    # 监控进度
    completed_gpus = set()
    progress_messages = {}
    total_images_all = sum(len(s) for s in data_shards if len(s) > 0)  # 总图片数
    
    def parse_progress(message):
        """解析进度消息，返回 (current, total)"""
        try:
            # 格式: "GPU0 Worker0: 已处理 125/1000 张图片 (12%)"
            import re
            match = re.search(r'(\d+)/(\d+)', message)
            if match:
                return int(match.group(1)), int(match.group(2))
        except:
            pass
        return 0, 0
    
    def print_progress():
        """打印单行覆盖式进度"""
        updated = False
        # 不用 empty()（manager.Queue 的 empty() 不可靠），改用 try/except 持续取直到队空
        while True:
            try:
                gpu_id, message = progress_queue.get_nowait()
                progress_messages[gpu_id] = message
                updated = True
            except Exception:
                break

        # 解析每个GPU的进度并计算总体进度
        gpu_progress = []
        total_processed = 0
        for gid in range(num_gpus):
            if gid in progress_messages:
                msg = progress_messages[gid]
                curr, tot = parse_progress(msg)
                total_processed += curr
                if tot > 0:
                    pct = curr * 100 // tot
                    gpu_progress.append(f"GPU{gid}:{pct}%")
        
        # 总体进度
        if total_images_all > 0:
            overall_pct = total_processed * 100 // total_images_all
            # 构建进度条
            bar_len = 30
            filled = overall_pct * bar_len // 100
            bar = '█' * filled + '░' * (bar_len - filled)
            # 单行覆盖输出
            progress_line = f"\r📈 进度: [{bar}] {overall_pct}% ({total_processed}/{total_images_all}) [{', '.join(gpu_progress)}]"
            print(progress_line, end='', flush=True)
    
    # 等待所有进程完成并收集结果
    print("\n📈 开始推理...")
    all_results = {}
    import time
    last_print_time = time.time()
    print_interval = 0.5  # 每0.5秒打印一次进度
    
    while len(completed_gpus) < len(processes):
        current_time = time.time()
        
        # 定期打印进度（每0.5秒固定触发，不依赖 empty()）
        if current_time - last_print_time >= print_interval:
            print_progress()
            last_print_time = current_time
        
        # 检查是否有新结果
        try:
            result = result_queue.get(timeout=0.1)  # 减少超时时间，更频繁检查进度
            if 'error' in result:
                print(f"\n❌ {result['error']}", flush=True)
                result_key = (result['gpu_id'], result.get('worker_id'))
                completed_gpus.add(result_key)
            else:
                # 使用gpu_id和worker_id的组合作为key
                result_key = (result['gpu_id'], result.get('worker_id'))
                all_results[result_key] = result
                completed_gpus.add(result_key)
                gpu_id = result['gpu_id']
                worker_id = result.get('worker_id')
                if worker_id is not None:
                    print(f"\n✅ GPU {gpu_id} Worker {worker_id} 完成", flush=True)
                else:
                    print(f"\n✅ GPU {gpu_id} 完成", flush=True)
        except QueueEmpty:
            # 超时是正常的，继续循环检查进度
            pass
    
    # 最后打印一次最终进度（换行结束）
    print_progress()
    print()  # 换行
    
    # 等待所有进程结束
    for p in processes:
        p.join()

    # 清空队列中的剩余消息，避免资源泄漏警告
    for q in [result_queue, progress_queue]:
        try:
            while not q.empty():
                q.get_nowait()
        except:
            pass
    
    # 短暂延迟确保资源释放
    time.sleep(0.5)

    # 关闭 Manager 以避免资源泄漏警告
    manager.shutdown()

    print("\n✅ 所有GPU处理完成，正在合并结果...")
    
    # 合并所有GPU和Worker的结果
    per_image_candidates = {}
    all_relations_info = []
    all_per_image_filter_stats = {}
    no_relation_filter_agg = {'pairs_filtered_total': 0, 'pairs_filtered_no_gt': 0, 'pairs_filtered_with_gt': 0,
                             'pairs_trigger_raw_filter': 0, 'pairs_protected_non_bg': 0, 'pairs_protected_obj_conf': 0}
    topk_filter_agg = {'topk_filtered_total': 0, 'topk_filtered_with_gt': 0, 'topk_filtered_no_gt': 0}
    
    # 按GPU ID和Worker ID顺序合并结果
    sorted_keys = sorted(all_results.keys(), key=lambda x: (x[0], x[1] if x[1] is not None else -1))
    for result_key in sorted_keys:
        result = all_results[result_key]
        if 'error' in result:
            continue
        
        # 合并每张图片的候选（如果同一张图片被多个worker处理，会合并候选列表）
        for image_id, candidates in result['per_image_candidates'].items():
            if image_id not in per_image_candidates:
                per_image_candidates[image_id] = []
            per_image_candidates[image_id].extend(candidates)
        
        # 合并关系信息
        all_relations_info.extend(result['all_relations_info'])
        
        # 合并过滤统计信息
        if 'per_image_filter_stats' in result:
            all_per_image_filter_stats.update(result['per_image_filter_stats'])
        
        # 合并 no-relation 过滤统计
        if 'no_relation_filter_stats' in result:
            s = result['no_relation_filter_stats']
            no_relation_filter_agg['pairs_filtered_total'] += s['pairs_filtered_total']
            no_relation_filter_agg['pairs_filtered_no_gt'] += s['pairs_filtered_no_gt']
            no_relation_filter_agg['pairs_filtered_with_gt'] += s['pairs_filtered_with_gt']
            no_relation_filter_agg['pairs_trigger_raw_filter'] += s.get('pairs_trigger_raw_filter', 0)
            no_relation_filter_agg['pairs_protected_non_bg'] += s.get('pairs_protected_non_bg', 0)
            no_relation_filter_agg['pairs_protected_obj_conf'] += s.get('pairs_protected_obj_conf', 0)

        # 合并 top-K pair 过滤统计
        if 'topk_filter_stats' in result:
            tk = result['topk_filter_stats']
            topk_filter_agg['topk_filtered_total'] += tk['topk_filtered_total']
            topk_filter_agg['topk_filtered_with_gt'] += tk['topk_filtered_with_gt']
            topk_filter_agg['topk_filtered_no_gt'] += tk['topk_filtered_no_gt']
    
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
                # 使用(subject_id, object_id, predicate)作为唯一标识，以区分同名物体
                subject_id = cand.get('subject_id', None)
                object_id = cand.get('object_id', None)
                if subject_id is not None and object_id is not None:
                    key = (subject_id, object_id, cand['gt_predicate'])
                else:
                    # 向后兼容：如果没有物体ID，则使用类别名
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
        image_relation_idx_map = {}  # (subject_id, object_id, gt_predicate) 或 (subject, object, gt_predicate) -> relation_idx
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
                # 使用物体ID进行匹配
                subject_id = cand.get('subject_id', None)
                object_id = cand.get('object_id', None)
                if subject_id is not None and object_id is not None:
                    key = (subject_id, object_id, cand['gt_predicate'])
                else:
                    # 向后兼容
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
    
    # 多GPU模式下，结果已经在process_data_shard中处理完成并合并
    # 现在直接进入结果统计和保存阶段
    
    print(f"\n✅ 预测完成！")
    print(f"   总图片数: {len(per_image_candidates)}")
    print(f"   总GT关系数: {len(all_relations_info)}")
    total_candidates = sum(len(candidates) for candidates in per_image_candidates.values())
    print(f"   总候选预测数: {total_candidates}")
    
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
    
    # 显示 no-relation 过滤统计
    nf_total = no_relation_filter_agg['pairs_filtered_total']
    nf_no_gt = no_relation_filter_agg['pairs_filtered_no_gt']
    nf_with_gt = no_relation_filter_agg['pairs_filtered_with_gt']
    nf_raw = no_relation_filter_agg['pairs_trigger_raw_filter']
    nf_non_bg_keep = no_relation_filter_agg['pairs_protected_non_bg']
    nf_obj_keep = no_relation_filter_agg['pairs_protected_obj_conf']
    if nf_total > 0:
        pct_no_gt = nf_no_gt / nf_total * 100
        print(f"\n📊 no-relation 过滤统计:")
        print(f"   被过滤的 pair 总数: {nf_total}")
        print(f"   其中确实无 GT 关系（正确过滤）: {nf_no_gt} ({pct_no_gt:.2f}%)")
        print(f"   其中有 GT 关系（误过滤）: {nf_with_gt} ({nf_with_gt/nf_total*100:.2f}%)")
        print(f"   原始触发过滤条件: {nf_raw}")
        if nf_non_bg_keep > 0 or nf_obj_keep > 0:
            print(f"   被非背景保护救回: {nf_non_bg_keep}")
            print(f"   被物体置信保护救回: {nf_obj_keep}")
    else:
        print(f"\n📊 no-relation 过滤统计: 无 pair 被过滤")

    # 显示 top-K pair 过滤统计
    tk_total = topk_filter_agg['topk_filtered_total']
    tk_with_gt = topk_filter_agg['topk_filtered_with_gt']
    tk_no_gt = topk_filter_agg['topk_filtered_no_gt']
    if tk_total > 0:
        print(f"\n📊 per-image top-K 过滤统计 (K={TOP_PAIRS_PER_IMAGE}):")
        print(f"   被过滤的 pair 总数: {tk_total}")
        print(f"   其中无 GT 关系（正确过滤）: {tk_no_gt} ({tk_no_gt/tk_total*100:.2f}%)")
        print(f"   其中有 GT 关系（误过滤）: {tk_with_gt} ({tk_with_gt/tk_total*100:.2f}%)")
    
    # 显示过滤统计信息（如果使用了预过滤结果）
    if all_per_image_filter_stats:
        print(f"\n📊 物体对过滤统计:")
        total_filter_pairs = sum(s['filter_statistics']['total_pairs'] for s in all_per_image_filter_stats.values())
        total_kept_pairs = sum(s['filter_statistics']['kept_pairs'] for s in all_per_image_filter_stats.values())
        total_gt_pairs_in_filter = sum(s['gt_recall_statistics']['total_gt_pairs'] for s in all_per_image_filter_stats.values())
        total_recalled_gt_pairs = sum(s['gt_recall_statistics']['recalled_gt_pairs'] for s in all_per_image_filter_stats.values())
        
        print(f"   总物体对数（过滤前）: {total_filter_pairs}")
        print(f"   保留物体对数（过滤后）: {total_kept_pairs}")
        print(f"   过滤率: {(1 - total_kept_pairs / total_filter_pairs) * 100:.2f}%" if total_filter_pairs > 0 else "   过滤率: N/A")
        print(f"   总GT物体对数: {total_gt_pairs_in_filter}")
        print(f"   召回GT物体对数: {total_recalled_gt_pairs}")
        print(f"   GT召回率: {total_recalled_gt_pairs / total_gt_pairs_in_filter * 100:.2f}%" if total_gt_pairs_in_filter > 0 else "   GT召回率: N/A")
    
    # 5. 计算Per-Image Recall@50并取平均
    print("\n📊 计算Per-Image Recall@50（每张图片独立计算再平均）...")
    recall_results = calculate_average_recall_at_k(per_image_candidates, k=50)
    
    # 5.1 计算Mean Recall@50（针对每个谓词类别）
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
        avg_non_gt_pairs = sum(r.get('non_gt_pairs', 0) for r in recall_results['per_image_results']) / len(recall_results['per_image_results'])
    else:
        avg_total_pairs = 0
        avg_gt_pairs = 0
        avg_non_gt_pairs = 0
    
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
    
    # 6. 显示每张图片的recall分布
    per_image_recalls = [r['recall@k'] for r in recall_results['per_image_results']]
    if per_image_recalls:
        print(f"\nRecall分布统计:")
        print(f"  最大值: {max(per_image_recalls):.4f}")
        print(f"  最小值: {min(per_image_recalls):.4f}")
        print(f"  中位数: {sorted(per_image_recalls)[len(per_image_recalls)//2]:.4f}")
    
    # 7. 为每张图片收集Top-100候选结果（用于快速评估）
    print("\n📦 正在整理每张图片的Top-100候选结果...")
    per_image_top100_candidates = {}
    total_top100_candidates = 0
    
    for image_id, candidates in per_image_candidates.items():
        # 按相似度排序
        sorted_candidates = sorted(candidates, key=lambda x: x['similarity'], reverse=True)
        # 取Top-100
        top100 = sorted_candidates[:min(100, len(sorted_candidates))]
        per_image_top100_candidates[image_id] = top100
        total_top100_candidates += len(top100)
    
    print(f"   收集了 {len(per_image_top100_candidates)} 张图片的Top-100候选")
    print(f"   总候选数: {total_top100_candidates}")
    
    # 7.2 保存每张图片的所有候选（用于完整评估）
    print("\n📦 正在整理每张图片的所有候选结果...")
    per_image_all_candidates = {}
    total_all_candidates = 0
    
    for image_id, candidates in per_image_candidates.items():
        # 按相似度排序（保持一致性）
        sorted_candidates = sorted(candidates, key=lambda x: x['similarity'], reverse=True)
        per_image_all_candidates[image_id] = sorted_candidates
        total_all_candidates += len(sorted_candidates)
    
    print(f"   收集了 {len(per_image_all_candidates)} 张图片的所有候选")
    print(f"   总候选数: {total_all_candidates}")
    
    # 8. 保存结果
    print(f"\n💾 正在保存结果到: {output_file}")
    output_data = {
        'summary': {
            'evaluation_method': 'per-image-all-pairs',
            'framework': 'ms-swift',
            'model_path': model_path,
            'total_images': len(per_image_candidates),
            'total_gt_relations': len(all_relations_info),
            'total_candidates': total_candidates,
            'total_top100_candidates': total_top100_candidates,  # 新增：Top-100候选总数
            'avg_recall@50': recall_results['avg_recall@k'],
            'mean_recall@50': mean_recall_results['mean_recall@k'],
            'total_recalled_relations': recall_results['total_recalled_relations'],
            'total_gt_relations': recall_results['total_gt_relations'],
            'num_valid_predicates': mean_recall_results['num_valid_predicates'],
            'images_with_insufficient_candidates': recall_results['images_with_insufficient_candidates'],
            # 新增配对统计
            'total_pairs': total_pairs,
            'total_gt_pairs': total_gt_pairs,
            'total_non_gt_pairs': total_pairs - total_gt_pairs,
            'avg_pairs_per_image': total_pairs / len(per_image_candidates) if len(per_image_candidates) > 0 else 0,
            'avg_gt_pairs_per_image': total_gt_pairs / len(per_image_candidates) if len(per_image_candidates) > 0 else 0,
            # 距离过滤统计
            'pair_filter_enabled': filtered_pairs_dict is not None,
            'filtered_pairs_file': args.filtered_pairs_file if args.filtered_pairs_file else None,
            'distance_filter_enabled': filtered_pairs_dict is not None and not args.disable_distance_filter,
            # no-relation 过滤统计
            'no_relation_filter_stats': no_relation_filter_agg,
            'no_relation_filter_rank': NO_RELATION_FILTER_RANK,
            'no_relation_filter_margin': NO_RELATION_FILTER_MARGIN,
            'no_relation_protect_non_bg_margin': NO_RELATION_PROTECT_NON_BG_MARGIN,
            'no_relation_obj_conf_guard': NO_RELATION_OBJ_CONF_GUARD,
            # top-K pair 过滤统计
            'topk_filter_stats': topk_filter_agg,
            'top_pairs_per_image': TOP_PAIRS_PER_IMAGE,
        },
        'per_image_results': recall_results['per_image_results'],
        'mean_recall_per_predicate': mean_recall_results['per_predicate_recall'],
        'all_relations': all_relations_info,
        'per_image_top100_candidates': per_image_top100_candidates,  # 每张图片的Top-100候选（用于快速评估）
        'per_image_all_candidates': per_image_all_candidates,  # 每张图片的所有候选（用于完整评估）
        'per_image_filter_stats': all_per_image_filter_stats,  # 过滤统计信息（如果使用了预过滤结果）
    }
    
    out_dir = os.path.dirname(output_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print("✅ 结果已保存！")
    
    # 9. 显示一些样例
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
    # 设置multiprocessing启动方法为'spawn'，以支持CUDA多进程
    # Linux系统默认使用'fork'，但CUDA不支持在fork的子进程中重新初始化
    # 必须在导入multiprocessing后、创建任何进程之前设置
    try:
        import multiprocessing
        if multiprocessing.get_start_method(allow_none=True) != 'spawn':
            multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        # 如果已经设置过启动方法，忽略错误
        pass
    
    main()
