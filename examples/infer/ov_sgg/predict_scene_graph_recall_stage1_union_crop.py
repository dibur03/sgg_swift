"""
场景图关系预测 Stage1 - Union Box 裁切版本 (使用ms-swift框架)

与 predict_scene_graph_recall_stage1.py 的区别：
1. 对每个 pair 使用两个物体框的 union box 作为输入图像裁切区域
2. 不再使用 bbox 特殊 token 和 object_ref，改用纯文本 query
3. 裁切时按像素坐标裁切（与 predict_object_class_recall 一致），不归一化到 0-1000

运行环境要求：
1. 需要安装ms-swift: pip install ms-swift 或在ms-swift项目根目录运行: pip install -e .
2. 或者设置PYTHONPATH: export PYTHONPATH=/public/home/xiaojw2025/ms-swift:$PYTHONPATH
3. 需要GPU环境和相关依赖：torch, PIL, numpy等

使用示例：
python predict_scene_graph_recall_stage1_union_crop.py --model_path Qwen/Qwen3-VL-Embedding-2B --num_gpus 2
"""

import json
import torch
from PIL import Image
import os
import sys
import warnings
from collections import defaultdict
from multiprocessing import Process, Queue, Manager
from concurrent.futures import ThreadPoolExecutor
import math
import argparse
import numpy as np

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
OUTPUT_FILE = "/public/home/xiaojw2025/Data/embedding_similarity/qwen3vl_embedding/result_recall_2000_filter_01_union_crop_20_nofiltertop20perimg.json"

# 默认使用的GPU数量（None表示使用所有可用GPU）
NUM_GPUS = None  # 设置为 None 使用所有GPU，或设置为具体数字如 2 表示只使用2个GPU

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
    "A subject and a object standing far apart from each other.",           # 空间隔离类
    "A subject and a object co-existing in the background without any interaction.",  # 被动共存类
    "A subject with no physical contact with the object.",                # 无物理接触类
]


def _expand_bbox(x1, y1, x2, y2, w, h, expand_ratio=0.1):
    """
    将 bbox 向外拓展 expand_ratio（如 0.1 表示 10%），遇到图像边界则不再拓展。
    返回 (new_x1, new_y1, new_x2, new_y2)，已 clamp 到 [0,w] x [0,h]。
    """
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return x1, y1, x2, y2
    delta_x = bw * expand_ratio / 2
    delta_y = bh * expand_ratio / 2
    new_x1 = max(0, x1 - delta_x)
    new_y1 = max(0, y1 - delta_y)
    new_x2 = min(w, x2 + delta_x)
    new_y2 = min(h, y2 + delta_y)
    return new_x1, new_y1, new_x2, new_y2


def get_union_bbox(bbox1, bbox2):
    """
    计算两个 bbox 的 union box。
    bbox: [x1, y1, x2, y2]
    返回: [min(x1), min(y1), max(x2), max(y2)]
    """
    if not (isinstance(bbox1, (list, tuple)) and len(bbox1) == 4):
        return bbox2 if isinstance(bbox2, (list, tuple)) and len(bbox2) == 4 else None
    if not (isinstance(bbox2, (list, tuple)) and len(bbox2) == 4):
        return bbox1
    x1 = min(bbox1[0], bbox2[0])
    y1 = min(bbox1[1], bbox2[1])
    x2 = max(bbox1[2], bbox2[2])
    y2 = max(bbox1[3], bbox2[3])
    return [x1, y1, x2, y2]


def crop_union_box_from_pil(image_obj, bbox1, bbox2, expand_ratio=0.1):
    """
    从 PIL 整图中按两个 bbox 的 union 区域裁剪，返回 PIL Image。
    使用像素坐标，与 predict_object_class_recall 的 crop_bbox_from_pil 一致。
    bbox: [x1, y1, x2, y2]，可为浮点；会向外拓展 expand_ratio（默认 10%），遇边界则不拓展。
    """
    if image_obj is None:
        return None
    union_bbox = get_union_bbox(bbox1, bbox2)
    if union_bbox is None:
        return None
    w, h = image_obj.size
    x1, y1, x2, y2 = union_bbox
    x1 = max(0, min(float(x1), w - 1e-6))
    y1 = max(0, min(float(y1), h - 1e-6))
    x2 = max(0, min(float(x2), w))
    y2 = max(0, min(float(y2), h))
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    x1, y1, x2, y2 = _expand_bbox(x1, y1, x2, y2, w, h, expand_ratio)
    x1, y1 = int(round(x1)), int(round(y1))
    x2, y2 = int(round(x2)), int(round(y2))
    x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h))
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return image_obj.crop((x1, y1, x2, y2))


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


def predict_relation(engine, image_obj, subject_obj, object_obj, 
                     original_width, original_height, predicate_vectors=None, expand_ratio=0.1, cropped=None):
    """
    预测关系，使用 union box 裁切图 + 纯文本 query（无 bbox token）。
    
    对每个 pair 使用两个物体框的 union box 裁切图像作为输入，
    不再使用 bbox 特殊 token，改用描述性 query。
    
    Args:
        engine: TransformersEngine实例
        image_obj: PIL Image对象（而不是路径），避免重复IO
        predicate_vectors: 预计算的谓词向量 [num_predicates, hidden_dim]，如果为None则实时计算
        expand_ratio: union box 裁切时的扩展比例（默认 0.1）
        cropped: 可选，预裁切好的 union box 图像；若提供则跳过裁切，直接使用
    """
    if cropped is None:
        cropped = crop_union_box_from_pil(
            image_obj, subject_obj['bbox'], object_obj['bbox'], expand_ratio=expand_ratio
        )
    if cropped is None:
        # 裁切失败时回退到整图
        cropped = image_obj
    
    subject_name = subject_obj['class_name']
    object_name = object_obj['class_name']
    
    # 新 query：不含 bbox，描述裁切图中的 subject 与 object 的谓词关系
    # query_text = (
    #     f"This cropped image shows a {subject_name} and a {object_name}. "
    #     f"Describe the predicate relationship between the subject and the object as the subject is *predicate* the object."
    # )
    query_text = (
    f"Analyze the relationship between the {subject_name} and the {object_name} in this image crop. "
    f"Focus strictly on visual evidence such as physical contact, active engagement, or explicit spatial framing. "
    f"Based on this evidence, provide the most accurate predicate connecting them.Output as the *** subject is predicate the object *** format. "
    f"If they are independent objects lacking any clear visual connection, your output must be 'no interaction' or 'no relation'."
)
    # 构建推理请求：传入裁切后的图像
    infer_request = InferRequest(
        messages=[{
            'role': 'user',
            'content': query_text
        }],
        images=[cropped]  # 传入 union box 裁切后的 PIL Image
    )
    
    # 执行推理（禁用 tqdm）
    resp_list = engine.infer([infer_request], use_tqdm=False)
    qry_embedding = torch.tensor(resp_list[0].data[0].embedding)
    
    # 计算与所有谓词的相似度
    predicate_scores = []
    
    if predicate_vectors is not None:
        # 使用预计算的谓词向量（逐个计算相似度）
        for i, predicate in enumerate(PREDICATES):
            similarity = (qry_embedding * predicate_vectors[i]).sum()
            predicate_scores.append({
                'predicate': predicate,
                'similarity': similarity.item()
            })
    else:
        # 原始方法：逐个编码谓词（保持向后兼容）
        for predicate in PREDICATES:
            pred_request = InferRequest(messages=[{
                'role': 'user',
                'content': f"The subject is {predicate} the object"
            }])
            pred_resp = engine.infer([pred_request], use_tqdm=False)
            pred_embedding = torch.tensor(pred_resp[0].data[0].embedding)
            
            similarity = (qry_embedding * pred_embedding).sum()
            predicate_scores.append({
                'predicate': predicate,
                'similarity': similarity.item()
            })
    
    # no relation：三种 query 分别计算相似度，取最大值（不做平均）
    no_relation_queries = [
        t.replace("[Subj]", subject_name).replace("[Obj]", object_name)
        for t in NO_RELATION_QUERY_TEMPLATES
    ]
    no_relation_requests = [
        InferRequest(messages=[{'role': 'user', 'content': q}]) for q in no_relation_queries
    ]
    no_relation_resps = engine.infer(no_relation_requests, use_tqdm=False)
    no_relation_similarities = [
        (qry_embedding * torch.tensor(r.data[0].embedding)).sum().item()
        for r in no_relation_resps
    ]
    max_no_relation_similarity = max(no_relation_similarities)
    
    return predicate_scores, max_no_relation_similarity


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
                       result_queue, progress_queue, filtered_pairs_dict=None, worker_id=None, expand_ratio=0.1, crop_workers=4, enable_no_relation_filter=True, no_relation_filter_rank=10):
    """
    在指定GPU上处理数据分片（支持多worker）
    
    Union Box 版本：对每个 pair 裁切 union box 区域作为输入图像。
    """
    device = f'cuda:{gpu_id}'
    torch.cuda.set_device(gpu_id)
    
    # 构建worker标识符（用于日志输出）
    worker_str = f"Worker{worker_id}" if worker_id is not None else ""
    gpu_worker_str = f"GPU{gpu_id}" + (f" {worker_str}" if worker_id is not None else "")
    
    try:
        # 加载模型（每个进程独立加载）
        if worker_id is not None:
            progress_queue.put((gpu_id, f"{gpu_worker_str}: 开始加载模型..."))
        
        # 使用ms-swift的TransformersEngine加载模型
        engine = TransformersEngine(
            model_path,
            task_type='embedding',
            torch_dtype=torch.float16,
            attn_impl=attn_impl,
            device_map={'': gpu_id}  # 指定GPU
        )
        
        # 获取或预计算谓词向量
        predicate_key = f"{gpu_id}_worker{worker_id}" if worker_id is not None else str(gpu_id)
        
        if predicate_key not in predicate_vectors_dict:
            predicate_vectors = precompute_predicate_vectors(
                engine, PREDICATES,
                progress_queue=progress_queue, gpu_id=gpu_id
            )
            predicate_vectors_dict[predicate_key] = predicate_vectors.cpu()
        else:
            predicate_vectors = predicate_vectors_dict[predicate_key]
            if worker_id is not None:
                progress_queue.put((gpu_id, f"{gpu_worker_str}: 使用共享谓词向量，开始处理图片..."))
            else:
                progress_queue.put((gpu_id, f"{gpu_worker_str}: 使用共享谓词向量，开始处理图片..."))
        
        per_image_candidates = {}
        all_relations_info = []
        per_image_filter_stats = {}
        processed_images = 0
        total_images = len(data_shard)
        # no-relation 过滤统计
        pairs_filtered_total = 0
        pairs_filtered_no_gt = 0   # 过滤掉的 pair 中确实无 GT 关系的占比
        pairs_filtered_with_gt = 0   # 过滤掉的 pair 中有 GT 关系的（误过滤）
        
        progress_queue.put((gpu_id, f"{gpu_worker_str}: 开始处理 {total_images} 张图片 (Union Box 裁切模式)"))
        
        for img_idx, img_data in enumerate(data_shard):
            image_id = img_data['image_id']
            image_path = img_data['image_path']
            objects = img_data['objects']
            relations = img_data['relations']
            
            if not os.path.exists(image_path):
                progress_queue.put((gpu_id, f"⚠️  {gpu_worker_str}: 图像不存在 {image_path}"))
                continue
            
            with Image.open(image_path) as img:
                image_array = np.array(img)
                image_obj = Image.fromarray(image_array)
                original_width, original_height = img.size
            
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
            
            filtered_pairs_set = None
            filter_stats = None
            gt_recall_stats = None
            
            if filtered_pairs_dict is not None and image_id in filtered_pairs_dict:
                filtered_pairs_data = filtered_pairs_dict[image_id]
                filtered_pairs_list = filtered_pairs_data.get('filtered_pairs', [])
                filtered_pairs_set = {(pair[0], pair[1]) for pair in filtered_pairs_list}
                filter_stats = filtered_pairs_data.get('statistics')
                gt_recall_stats = filtered_pairs_data.get('gt_recall_statistics')
                
                if progress_queue is not None and filter_stats:
                    progress_queue.put((gpu_id, f"{gpu_worker_str}: 图片{image_id} - 使用预过滤结果，保留 {filter_stats.get('kept_pairs', len(filtered_pairs_set))} 对物体对"))
            
            if filtered_pairs_set is not None:
                pairs_list = list(filtered_pairs_set)
                # 并行预裁切（crop_workers>1 时用线程池加速）
                if crop_workers > 1 and len(pairs_list) > 1:
                    def _crop_one(args):
                        sid, oid = args
                        so, oo = obj_dict[sid], obj_dict[oid]
                        c = crop_union_box_from_pil(image_obj, so['bbox'], oo['bbox'], expand_ratio)
                        return (sid, oid, c)
                    with ThreadPoolExecutor(max_workers=min(crop_workers, len(pairs_list))) as ex:
                        pre_cropped = list(ex.map(_crop_one, pairs_list))
                else:
                    pre_cropped = []
                    for subject_id, object_id in pairs_list:
                        subject_obj = obj_dict[subject_id]
                        object_obj = obj_dict[object_id]
                        c = crop_union_box_from_pil(image_obj, subject_obj['bbox'], object_obj['bbox'], expand_ratio)
                        pre_cropped.append((subject_id, object_id, c))
                
                for subject_id, object_id, pre_crop in pre_cropped:
                    subject_obj = obj_dict[subject_id]
                    object_obj = obj_dict[object_id]
                    cropped = pre_crop if pre_crop is not None else image_obj
                    
                    predicate_scores, max_no_relation_similarity = predict_relation(
                        engine, image_obj,
                        subject_obj, object_obj,
                        original_width, original_height,
                        predicate_vectors=predicate_vectors,
                        expand_ratio=expand_ratio,
                        cropped=cropped
                    )
                    
                    has_gt = (subject_id, object_id) in gt_relations_map
                    gt_predicates = gt_relations_map.get((subject_id, object_id), [])
                    
                    # no-relation 过滤：若 max(三个 no-relation 相似度) > 第 K 名谓词相似度，则过滤掉该 pair
                    if enable_no_relation_filter:
                        top_k_predicates = sorted(predicate_scores, key=lambda x: x['similarity'], reverse=True)[:no_relation_filter_rank]
                        if len(top_k_predicates) >= no_relation_filter_rank and max_no_relation_similarity > top_k_predicates[no_relation_filter_rank - 1]['similarity']:
                            pairs_filtered_total += 1
                            if has_gt:
                                pairs_filtered_with_gt += 1
                            else:
                                pairs_filtered_no_gt += 1
                            continue  # 过滤掉该 pair
                    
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
            else:
                object_ids = list(obj_dict.keys())
                pairs_list = [(object_ids[i], object_ids[j]) for i in range(len(object_ids)) for j in range(len(object_ids)) if i != j]
                # 并行预裁切（crop_workers>1 时用线程池加速）
                if crop_workers > 1 and len(pairs_list) > 1:
                    def _crop_one(args):
                        sid, oid = args
                        so, oo = obj_dict[sid], obj_dict[oid]
                        c = crop_union_box_from_pil(image_obj, so['bbox'], oo['bbox'], expand_ratio)
                        return (sid, oid, c)
                    with ThreadPoolExecutor(max_workers=min(crop_workers, len(pairs_list))) as ex:
                        pre_cropped = list(ex.map(_crop_one, pairs_list))
                else:
                    pre_cropped = []
                    for subject_id, object_id in pairs_list:
                        subject_obj = obj_dict[subject_id]
                        object_obj = obj_dict[object_id]
                        c = crop_union_box_from_pil(image_obj, subject_obj['bbox'], object_obj['bbox'], expand_ratio)
                        pre_cropped.append((subject_id, object_id, c))
                
                for subject_id, object_id, pre_crop in pre_cropped:
                    subject_obj = obj_dict[subject_id]
                    object_obj = obj_dict[object_id]
                    cropped = pre_crop if pre_crop is not None else image_obj
                    
                    predicate_scores, max_no_relation_similarity = predict_relation(
                        engine, image_obj,
                        subject_obj, object_obj,
                        original_width, original_height,
                        predicate_vectors=predicate_vectors,
                        expand_ratio=expand_ratio,
                        cropped=cropped
                    )
                    
                    has_gt = (subject_id, object_id) in gt_relations_map
                    gt_predicates = gt_relations_map.get((subject_id, object_id), [])
                    
                    # no-relation 过滤：若 max(三个 no-relation 相似度) > 第 K 名谓词相似度，则过滤掉该 pair
                    if enable_no_relation_filter:
                        top_k_predicates = sorted(predicate_scores, key=lambda x: x['similarity'], reverse=True)[:no_relation_filter_rank]
                        if len(top_k_predicates) >= no_relation_filter_rank and max_no_relation_similarity > top_k_predicates[no_relation_filter_rank - 1]['similarity']:
                            pairs_filtered_total += 1
                            if has_gt:
                                pairs_filtered_with_gt += 1
                            else:
                                pairs_filtered_no_gt += 1
                            continue  # 过滤掉该 pair
                    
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
            
            per_image_candidates[image_id] = image_candidates
            
            if filter_stats is not None:
                per_image_filter_stats[image_id] = {
                    'filter_statistics': filter_stats,
                    'gt_recall_statistics': gt_recall_stats
                }
            
            processed_images += 1
            
            if processed_images % 5 == 0 or processed_images == total_images:
                progress_queue.put((gpu_id, f"{gpu_worker_str}: 已处理 {processed_images}/{total_images} 张图片 ({processed_images*100//total_images}%)"))
        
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
    parser = argparse.ArgumentParser(description='场景图关系预测 (Union Box 裁切版本)')
    parser.add_argument('--num_gpus', type=int, default=None,
                        help='指定使用的GPU数量')
    parser.add_argument('--input_file', type=str, default=None,
                        help='输入文件路径')
    parser.add_argument('--output_file', type=str, default=None,
                        help='输出文件路径')
    parser.add_argument('--filtered_pairs_file', type=str, default="/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/filtered_pairs_2000_01.json",
                        help='预过滤结果文件路径')
    parser.add_argument('--workers_per_gpu', type=int, default=4,
                        help='每个GPU上的worker进程数（>1 可增加CPU并行度，但会占用更多显存）')
    parser.add_argument('--model_path', type=str, default='/inspurfs/group/hexm/ov_sgg/models/Qwen3-VL-Embedding-2B',
                        help='模型路径')
    parser.add_argument('--expand_ratio', type=float, default=0.1,
                        help='Union box 裁切时的扩展比例（默认 0.1 即 10%%）')
    parser.add_argument('--crop_workers', type=int, default=4,
                        help='每张图内并行裁切使用的线程数（默认 4，设为 1 则禁用并行裁切）')
    parser.add_argument('--disable_no_relation_filter', action='store_true',
                        help='禁用 no-relation 过滤，保留所有 pair（用于 crop 下无过滤的对照实验）')
    parser.add_argument('--no_relation_filter_rank', type=int, default=20,
                        help='no-relation 过滤的排名阈值：若 max(no-relation相似度) > 第 K 名谓词相似度则过滤（默认 10）')
    parser.add_argument('--top_predicates_per_pair', type=int, default=20,
                        help='计算每张图 top100 时，每个 pair 只取前 K 个谓词分数参与排序（默认 20，设为 50 则用全部谓词）')
    args = parser.parse_args()
    
    num_gpus_to_use = args.num_gpus
    if num_gpus_to_use is None:
        num_gpus_to_use = os.environ.get('NUM_GPUS')
        if num_gpus_to_use is not None:
            num_gpus_to_use = int(num_gpus_to_use)
        else:
            num_gpus_to_use = NUM_GPUS
    
    input_file = args.input_file if args.input_file else INPUT_FILE
    output_file = args.output_file if args.output_file else OUTPUT_FILE
    if args.disable_no_relation_filter and output_file == OUTPUT_FILE:
        # 无过滤实验默认输出到不同文件，避免覆盖
        base, ext = os.path.splitext(output_file)
        output_file = f"{base}_no_filter{ext}"
        print(f"⚠️  禁用 no-relation 过滤，输出将保存到: {output_file}")
    
    print("="*80)
    print("场景图关系预测 (Union Box 裁切版本 - ms-swift框架)")
    if args.disable_no_relation_filter:
        print("   [实验模式] 已禁用 no-relation 过滤")
    else:
        print(f"   no-relation 过滤排名阈值: {args.no_relation_filter_rank}")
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
    
    print(f"\n📖 正在加载数据: {input_file}")
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    total_images = len(data)
    total_relations = sum(len(img['relations']) for img in data)
    print(f"   加载了 {total_images} 张图片，共 {total_relations} 个关系")
    print(f"   Union box 裁切扩展比例: {args.expand_ratio}")
    print(f"   每张图内并行裁切线程数: {args.crop_workers}")
    
    filtered_pairs_dict = None
    if args.filtered_pairs_file:
        print(f"\n📖 正在加载预过滤结果: {args.filtered_pairs_file}")
        if not os.path.exists(args.filtered_pairs_file):
            print(f"❌ 错误: 过滤结果文件不存在: {args.filtered_pairs_file}")
            return
        
        with open(args.filtered_pairs_file, 'r', encoding='utf-8') as f:
            filter_data = json.load(f)
        
        if 'filtered_results' in filter_data:
            filtered_pairs_dict = filter_data['filtered_results']
            print(f"   加载了 {len(filtered_pairs_dict)} 张图片的过滤结果")
            
            if 'summary' in filter_data:
                summary = filter_data['summary']
                print(f"   总物体对数: {summary.get('total_pairs', 'N/A')}")
                print(f"   保留物体对数: {summary.get('total_kept_pairs', 'N/A')}")
                print(f"   整体保留率: {summary.get('overall_keep_ratio', 0)*100:.2f}%")
        else:
            print("⚠️  警告: 过滤结果文件格式不正确，将使用所有物体对")
    else:
        print(f"\n🔍 未提供预过滤结果文件，将使用所有物体对")
    
    model_path = args.model_path
    print(f"\n🤖 模型路径: {model_path}")
    print(f"   注意力机制: {_attn_type}")
    
    print(f"\n📊 数据分片: 将 {total_images} 张图片分配到 {num_gpus} 个GPU")
    data_shards = []
    images_per_gpu = math.ceil(total_images / num_gpus)
    for i in range(num_gpus):
        start_idx = i * images_per_gpu
        end_idx = min((i + 1) * images_per_gpu, total_images)
        shard = data[start_idx:end_idx]
        data_shards.append(shard)
        print(f"   GPU {i}: {len(shard)} 张图片 (索引 {start_idx}-{end_idx-1})")
    
    workers_per_gpu = args.workers_per_gpu
    total_workers = num_gpus * workers_per_gpu
    
    if workers_per_gpu > 1:
        print(f"\n📊 Worker分片: 每个GPU将使用 {workers_per_gpu} 个worker并行处理")
        print(f"   总worker数: {total_workers}")
    
    print(f"\n🚀 开始多GPU并行推理 (Union Box 裁切模式)...\n")
    
    manager = Manager()
    predicate_vectors_dict = manager.dict()
    if filtered_pairs_dict is not None:
        shared_filtered_pairs_dict = manager.dict(filtered_pairs_dict)
    else:
        shared_filtered_pairs_dict = None
    result_queue = Queue()
    progress_queue = Queue()
    
    worker_tasks = []
    for gpu_id in range(num_gpus):
        if len(data_shards[gpu_id]) > 0:
            if workers_per_gpu > 1:
                worker_shards = split_data_shard(data_shards[gpu_id], workers_per_gpu)
                for worker_id in range(workers_per_gpu):
                    if len(worker_shards[worker_id]) > 0:
                        worker_tasks.append((gpu_id, worker_id, worker_shards[worker_id]))
            else:
                worker_tasks.append((gpu_id, None, data_shards[gpu_id]))
    
    processes = []
    for gpu_id, worker_id, worker_shard in worker_tasks:
        p = Process(
            target=process_data_shard,
            args=(gpu_id, worker_shard, model_path, _attn_type, 
                  predicate_vectors_dict, result_queue, progress_queue,
                  shared_filtered_pairs_dict, worker_id, args.expand_ratio, args.crop_workers,
                  not args.disable_no_relation_filter, args.no_relation_filter_rank)
        )
        p.start()
        processes.append(p)
        if worker_id is not None:
            print(f"   ✅ 启动GPU {gpu_id} Worker {worker_id}进程 (处理 {len(worker_shard)} 张图片)")
        else:
            print(f"   ✅ 启动GPU {gpu_id}进程 (处理 {len(worker_shard)} 张图片)")
    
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
    import time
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
                print(f"\n❌ {result['error']}", flush=True)
                result_key = (result['gpu_id'], result.get('worker_id'))
                completed_gpus.add(result_key)
            else:
                result_key = (result['gpu_id'], result.get('worker_id'))
                all_results[result_key] = result
                completed_gpus.add(result_key)
                gpu_id = result['gpu_id']
                worker_id = result.get('worker_id')
                if worker_id is not None:
                    print(f"\n   ✅ GPU {gpu_id} Worker {worker_id} 完成", flush=True)
                else:
                    print(f"\n   ✅ GPU {gpu_id} 完成", flush=True)
        except:
            pass
    
    print_progress()
    
    for p in processes:
        p.join()
        p.terminate()
    
    print("\n✅ 所有GPU处理完成，正在合并结果...")
    
    per_image_candidates = {}
    all_relations_info = []
    all_per_image_filter_stats = {}
    no_relation_filter_agg = {'pairs_filtered_total': 0, 'pairs_filtered_no_gt': 0, 'pairs_filtered_with_gt': 0}
    
    sorted_keys = sorted(all_results.keys(), key=lambda x: (x[0], x[1] if x[1] is not None else -1))
    for result_key in sorted_keys:
        result = all_results[result_key]
        if 'error' in result:
            continue
        
        for image_id, candidates in result['per_image_candidates'].items():
            if image_id not in per_image_candidates:
                per_image_candidates[image_id] = []
            per_image_candidates[image_id].extend(candidates)
        
        all_relations_info.extend(result['all_relations_info'])
        
        if 'per_image_filter_stats' in result:
            all_per_image_filter_stats.update(result['per_image_filter_stats'])
        
        if 'no_relation_filter_stats' in result:
            s = result['no_relation_filter_stats']
            no_relation_filter_agg['pairs_filtered_total'] += s['pairs_filtered_total']
            no_relation_filter_agg['pairs_filtered_no_gt'] += s['pairs_filtered_no_gt']
            no_relation_filter_agg['pairs_filtered_with_gt'] += s['pairs_filtered_with_gt']
    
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
    
    total_candidates = sum(len(candidates) for candidates in per_image_candidates.values())
    total_pairs = 0
    total_gt_pairs = 0
    for candidates in per_image_candidates.values():
        pairs_in_image = set((cand['subject'], cand['object']) for cand in candidates)
        gt_pairs_in_image = set((cand['subject'], cand['object']) for cand in candidates if cand['has_gt'])
        total_pairs += len(pairs_in_image)
        total_gt_pairs += len(gt_pairs_in_image)
    
    # no-relation 过滤统计
    nf_total = no_relation_filter_agg['pairs_filtered_total']
    nf_no_gt = no_relation_filter_agg['pairs_filtered_no_gt']
    nf_with_gt = no_relation_filter_agg['pairs_filtered_with_gt']
    if nf_total > 0:
        pct_no_gt = nf_no_gt / nf_total * 100
        print(f"\n📊 no-relation 过滤统计:")
        print(f"   被过滤的 pair 总数: {nf_total}")
        print(f"   其中确实无 GT 关系（正确过滤）: {nf_no_gt} ({pct_no_gt:.2f}%)")
        print(f"   其中有 GT 关系（误过滤）: {nf_with_gt} ({nf_with_gt/nf_total*100:.2f}%)")
    else:
        print(f"\n📊 no-relation 过滤统计: 无 pair 被过滤")
    
    recall_results = calculate_average_recall_at_k(per_image_candidates, k=50)
    mean_recall_results = calculate_mean_recall_per_predicate(per_image_candidates, PREDICATES, k=50)
    
    # 计算 top100：每个 pair 只取前 top_predicates_per_pair 个谓词分数参与排序
    top_pred_k = args.top_predicates_per_pair
    if top_pred_k != 50:
        print(f"\n📊 Top100 计算: 每个 pair 仅取前 {top_pred_k} 个谓词参与排序")
    per_image_top100_candidates = {}
    total_top100_candidates = 0
    for image_id, candidates in per_image_candidates.items():
        # 按 (subject_id, object_id) 分组
        pair_to_cands = defaultdict(list)
        for c in candidates:
            pk = (c.get('subject_id'), c.get('object_id'))
            pair_to_cands[pk].append(c)
        # 每个 pair 只保留前 top_pred_k 个谓词（按 similarity 排序）
        reduced_candidates = []
        for pk, cands in pair_to_cands.items():
            sorted_by_sim = sorted(cands, key=lambda x: x['similarity'], reverse=True)
            reduced_candidates.extend(sorted_by_sim[:top_pred_k])
        # 再按 similarity 排序，取 top100
        sorted_reduced = sorted(reduced_candidates, key=lambda x: x['similarity'], reverse=True)
        top100 = sorted_reduced[:min(100, len(sorted_reduced))]
        per_image_top100_candidates[image_id] = top100
        total_top100_candidates += len(top100)
    
    per_image_all_candidates = {}
    for image_id, candidates in per_image_candidates.items():
        sorted_candidates = sorted(candidates, key=lambda x: x['similarity'], reverse=True)
        per_image_all_candidates[image_id] = sorted_candidates
    
    print(f"\n💾 正在保存结果到: {output_file}")
    output_data = {
        'summary': {
            'evaluation_method': 'per-image-all-pairs-union-crop',
            'framework': 'ms-swift',
            'model_path': model_path,
            'union_crop': True,
            'expand_ratio': args.expand_ratio,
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
            'pair_filter_enabled': filtered_pairs_dict is not None,
            'filtered_pairs_file': args.filtered_pairs_file if args.filtered_pairs_file else None,
            'no_relation_filter_stats': no_relation_filter_agg,
            'no_relation_filter_rank': args.no_relation_filter_rank,
            'top_predicates_per_pair': top_pred_k
        },
        'per_image_results': recall_results['per_image_results'],
        'mean_recall_per_predicate': mean_recall_results['per_predicate_recall'],
        'all_relations': all_relations_info,
        'per_image_top100_candidates': per_image_top100_candidates,
        'per_image_all_candidates': per_image_all_candidates,
        'per_image_filter_stats': all_per_image_filter_stats,
    }
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print("✅ 结果已保存！")


if __name__ == "__main__":
    try:
        import multiprocessing
        if multiprocessing.get_start_method(allow_none=True) != 'spawn':
            multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    
    main()
