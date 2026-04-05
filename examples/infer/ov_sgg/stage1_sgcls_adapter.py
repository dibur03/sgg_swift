"""
Stage1 SGCLS 适配器 - 使用预测的物体类别进行关系预测

此脚本改造自 predict_scene_graph_recall_stage1.py，适配 sgcls 设置：
- 输入：GT bbox + 预测的物体类别（来自 predict_object_class_recall.py）
- 处理：使用 Top-3 预测类别进行关系推理
- 输出：与原版 Stage1 兼容的格式

关键改造点：
1. 加载物体分类结果，获取每个物体的 Top-3 预测类别
2. 在关系推理时，使用 Top-1 类别构建 query（因为关系模型只能处理一个类别对）
3. 在输出中保留 Top-3 类别信息，供后续评估使用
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
from typing import Dict, List, Tuple, Any

# 添加ms-swift根目录到Python路径
script_dir = os.path.dirname(os.path.abspath(__file__))
ms_swift_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
if ms_swift_root not in sys.path:
    sys.path.insert(0, ms_swift_root)

from swift.infer_engine import InferRequest, TransformersEngine


def check_flash_attention_support():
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
    is_supported, message = check_flash_attention_support()
    print("\n" + "="*80)
    print("注意力机制配置")
    print("="*80)
    if is_supported:
        print(f"✅ {message}")
        return "flash_attention_2"
    else:
        print(f"⚠️  {message}")
        pytorch_version = torch.__version__
        major, minor = map(int, pytorch_version.split('.')[:2])
        if major >= 2:
            print("   降级使用: Scaled Dot Product Attention (SDPA)")
            return "sdpa"
        else:
            print("   降级使用: Eager Attention (标准实现)")
            return "eager"


_attn_type = configure_attention_backend()

# 默认配置
INPUT_FILE = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json"
OBJ_RESULT_FILE = "/public/home/xiaojw2025/ms-swift/examples/infer/ov_sgg/object_class_recall_results.json"
OUTPUT_FILE = "/public/home/xiaojw2025/Data/stage1_sgcls/stage1_sgcls_results.json"

NUM_GPUS = None
OBJ_TOP_K = 3  # 使用 Top-3 物体类别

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


def load_object_predictions(obj_result_file: str) -> Dict[str, List[Tuple[str, float]]]:
    """
    从物体分类结果加载每个物体的 Top-K 预测类别
    
    Returns:
        {obj_id: [(class_name, score), ...]}  # 按分数降序排列
    """
    print(f"📖 加载物体分类结果: {obj_result_file}")
    with open(obj_result_file, 'r', encoding='utf-8') as f:
        obj_data = json.load(f)
    
    obj_predictions = {}
    
    for pred in obj_data.get('predictions', []):
        obj_id = str(pred.get('obj_id', ''))
        if not obj_id:
            continue
        
        # 从 score_dict 获取所有类别的分数
        score_dict = pred.get('score_dict', {})
        if not score_dict:
            continue
        
        # 按分数降序排序，取 Top-K
        sorted_scores = sorted(
            score_dict.items(),
            key=lambda x: x[1],
            reverse=True
        )[:OBJ_TOP_K]
        
        obj_predictions[obj_id] = sorted_scores
    
    print(f"   ✓ 加载了 {len(obj_predictions)} 个物体的 Top-{OBJ_TOP_K} 预测")
    return obj_predictions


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
    """预计算所有谓词的向量表示"""
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 开始预计算谓词向量..."))
    
    infer_requests = []
    for predicate in predicates:
        predicate_text = f"The subject is {predicate} the object"
        infer_requests.append(InferRequest(messages=[{
            'role': 'user',
            'content': predicate_text
        }]))
    
    resp_list = engine.infer(infer_requests, use_tqdm=False)
    
    predicate_vectors = []
    for resp in resp_list:
        embedding = torch.tensor(resp.data[0].embedding)
        predicate_vectors.append(embedding.unsqueeze(0))
    
    predicate_vectors = torch.cat(predicate_vectors, dim=0)
    
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 谓词向量预计算完成，shape: {predicate_vectors.shape}"))
    
    return predicate_vectors


def predict_relation_sgcls(engine, image_obj, subject_obj, object_obj,
                           subject_pred_class, object_pred_class,
                           original_width, original_height, predicate_vectors=None):
    """
    SGCLS 版本的关系预测 - 使用预测的物体类别
    
    Args:
        subject_pred_class: 主体物体的预测类别（Top-1）
        object_pred_class: 客体物体的预测类别（Top-1）
    """
    # 使用预测的类别构建 bbox token
    subj_bbox_token = format_bbox_as_special_token(
        subject_obj['bbox'], True, original_width, original_height
    )
    obj_bbox_token = format_bbox_as_special_token(
        object_obj['bbox'], True, original_width, original_height
    )
    
    # 使用预测的类别名（而非 GT 类别名）
    subj_ref = format_object_with_ref(subject_pred_class)
    obj_ref = format_object_with_ref(object_pred_class)
    
    # 构建 query 文本 - 关键改造点：使用预测类别
    query_text = (
        f"In the given image, the subject {subj_ref} is located at {subj_bbox_token}, "
        f"the object {obj_ref} is located at {obj_bbox_token}. "
        f"Please describe the predicate relationship between the subject and the object "
        f"as the subject is *predicate* the object."
    )
    
    # 构建推理请求
    infer_request = InferRequest(
        messages=[{
            'role': 'user',
            'content': query_text
        }],
        images=[image_obj]
    )
    
    # 执行推理
    resp_list = engine.infer([infer_request], use_tqdm=False)
    qry_embedding = torch.tensor(resp_list[0].data[0].embedding)
    
    # 计算与所有谓词的相似度
    predicate_scores = []
    
    if predicate_vectors is not None:
        for i, predicate in enumerate(PREDICATES):
            similarity = (qry_embedding * predicate_vectors[i]).sum()
            predicate_scores.append({
                'predicate': predicate,
                'similarity': similarity.item()
            })
    else:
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
    
    return predicate_scores


def process_data_shard_sgcls(gpu_id, data_shard, obj_predictions, model_path, attn_impl,
                             predicate_vectors_dict, result_queue, progress_queue):
    """
    处理数据分片（SGCLS 版本）
    
    关键改造：
    1. 使用 obj_predictions 获取预测类别
    2. 关系推理时使用 Top-1 预测类别
    3. 输出中保留 Top-3 类别和分数
    """
    device = f'cuda:{gpu_id}'
    torch.cuda.set_device(gpu_id)
    
    try:
        # 加载模型
        print(f"[GPU{gpu_id}] 开始加载模型...", flush=True)
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 开始加载模型..."))
        engine = TransformersEngine(
            model_path,
            task_type='embedding',
            torch_dtype=torch.float16,
            attn_impl=attn_impl,
            device_map={'': gpu_id}
        )
        print(f"[GPU{gpu_id}] 模型加载完成，开始预计算谓词向量（首次推理需预热，约1-2分钟）...", flush=True)
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 模型加载完成，预计算谓词向量中..."))

        # 获取或预计算谓词向量
        if str(gpu_id) not in predicate_vectors_dict:
            predicate_vectors = precompute_predicate_vectors(
                engine, PREDICATES,
                progress_queue=progress_queue, gpu_id=gpu_id
            )
            predicate_vectors_dict[str(gpu_id)] = predicate_vectors.cpu()
            print(f"[GPU{gpu_id}] 谓词向量预计算完成，开始处理图片...", flush=True)
        else:
            predicate_vectors = predicate_vectors_dict[str(gpu_id)]
            print(f"[GPU{gpu_id}] 使用共享谓词向量，开始处理图片...", flush=True)
            progress_queue.put((gpu_id, f"GPU{gpu_id}: 使用共享谓词向量，开始处理图片..."))
        
        per_image_candidates = {}
        all_relations_info = []
        processed_images = 0
        total_images = len(data_shard)
        
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 开始处理 {total_images} 张图片"))
        
        for img_idx, img_data in enumerate(data_shard):
            image_id = img_data['image_id']
            image_path = img_data['image_path']
            objects = img_data['objects']
            relations = img_data['relations']
            
            if not os.path.exists(image_path):
                progress_queue.put((gpu_id, f"⚠️  GPU{gpu_id}: 图像不存在 {image_path}"))
                continue
            
            # 加载图片
            with Image.open(image_path) as img:
                image_array = np.array(img)
                image_obj = Image.fromarray(image_array)
                original_width, original_height = img.size
            
            # 创建物体ID到物体信息的映射
            obj_dict = {obj['id']: obj for obj in objects}
            
            # 为每个物体获取预测的 Top-K 类别
            obj_pred_classes = {}
            for obj_id in obj_dict:
                obj_id_str = str(obj_id)
                if obj_id_str in obj_predictions:
                    obj_pred_classes[obj_id] = obj_predictions[obj_id_str]
                else:
                    # 如果没有预测结果，使用 GT 类别作为 fallback
                    obj_pred_classes[obj_id] = [(obj_dict[obj_id]['class_name'], 1.0)]
            
            # 初始化候选列表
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
            
            # 对所有物体进行两两配对
            object_ids = list(obj_dict.keys())
            for i, subject_id in enumerate(object_ids):
                for j, object_id in enumerate(object_ids):
                    if i == j:
                        continue
                    
                    subject_obj = obj_dict[subject_id]
                    object_obj = obj_dict[object_id]
                    
                    # 获取 Top-1 预测类别用于关系推理
                    subject_pred_class = obj_pred_classes[subject_id][0][0] if obj_pred_classes[subject_id] else subject_obj['class_name']
                    object_pred_class = obj_pred_classes[object_id][0][0] if obj_pred_classes[object_id] else object_obj['class_name']
                    
                    # 获取物体分数（用于后续 triple_score 计算）
                    subject_scores = {cls: score for cls, score in obj_pred_classes[subject_id]}
                    object_scores = {cls: score for cls, score in obj_pred_classes[object_id]}
                    
                    # 预测关系 - 使用预测的 Top-1 类别
                    predicate_scores = predict_relation_sgcls(
                        engine, image_obj,
                        subject_obj, object_obj,
                        subject_pred_class, object_pred_class,
                        original_width, original_height,
                        predicate_vectors=predicate_vectors
                    )
                    
                    # 判断该配对是否有GT关系
                    has_gt = (subject_id, object_id) in gt_relations_map
                    gt_predicates = gt_relations_map.get((subject_id, object_id), [])
                    
                    # 记录关系信息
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
                    
                    # 将该配对的 50 个谓词候选加入候选池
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
                        
                        # 关键：输出中保留 Top-3 类别和分数信息
                        image_candidates.append({
                            'relation_idx': relation_idx,
                            'global_relation_idx': -1,
                            'image_id': image_id,
                            'subject_id': subject_id,
                            'object_id': object_id,
                            'subject': subject_obj['class_name'],  # GT 类别（用于评估）
                            'object': object_obj['class_name'],
                            'gt_predicate': gt_predicates[0] if gt_predicates else None,
                            'gt_predicates': gt_predicates,
                            'predicted_predicate': pred_score['predicate'],
                            'similarity': pred_score['similarity'],
                            'is_correct': is_correct,
                            'has_gt': has_gt,
                            # SGCLS 特有字段：预测的物体类别和分数
                            'subject_pred_classes': obj_pred_classes[subject_id],  # [(class, score), ...]
                            'object_pred_classes': obj_pred_classes[object_id],
                            'subject_pred_class': subject_pred_class,  # Top-1
                            'object_pred_class': object_pred_class,
                        })
            
            per_image_candidates[image_id] = image_candidates
            processed_images += 1
            
            if processed_images % 5 == 0 or processed_images == total_images:
                progress_queue.put((gpu_id, f"GPU{gpu_id}: 已处理 {processed_images}/{total_images} 张图片 ({processed_images*100//total_images}%)"))
        
        # 将结果放入队列
        result_queue.put({
            'gpu_id': gpu_id,
            'per_image_candidates': per_image_candidates,
            'all_relations_info': all_relations_info,
        })
        
        progress_queue.put((gpu_id, f"✅ GPU{gpu_id}: 完成处理 {processed_images} 张图片"))
        
    except Exception as e:
        import traceback
        error_msg = f"GPU{gpu_id}处理失败: {str(e)}\n{traceback.format_exc()}"
        result_queue.put({
            'gpu_id': gpu_id,
            'error': error_msg
        })
        progress_queue.put((gpu_id, f"❌ {error_msg}"))


def calculate_recall_at_k_per_image(image_candidate_predictions, k=50):
    """计算单张图片的recall@k（与原版一致）"""
    gt_relations = set()
    for pred in image_candidate_predictions:
        if pred['has_gt'] and pred['relation_idx'] >= 0:
            gt_relations.add(pred['relation_idx'])
    
    # 过滤掉 no relation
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
    
    return {
        'recall@k': recall,
        'k': k,
        'actual_k': actual_k,
        'recalled_relations': len(recalled_relations),
        'total_gt_relations': total_gt_relations,
    }


def main():
    parser = argparse.ArgumentParser(description='Stage1 SGCLS 适配器 - 使用预测的物体类别进行关系预测')
    parser.add_argument('--num_gpus', type=int, default=None,
                        help='指定使用的GPU数量')
    parser.add_argument('--input_file', type=str, default=INPUT_FILE,
                        help='输入文件路径（VG150 测试数据）')
    parser.add_argument('--obj_result_file', type=str, default=OBJ_RESULT_FILE,
                        help='物体分类结果文件路径（predict_object_class_recall.py 的输出）')
    parser.add_argument('--output_file', type=str, default=OUTPUT_FILE,
                        help='输出文件路径')
    parser.add_argument('--model_path', type=str, 
                        default='/inspurfs/group/hexm/ov_sgg/models/Qwen3-VL-Embedding-2B',
                        help='模型路径')
    parser.add_argument('--obj_top_k', type=int, default=3,
                        help='使用的物体类别 Top-K 数量（默认: 3）')
    
    args = parser.parse_args()
    
    global OBJ_TOP_K
    OBJ_TOP_K = args.obj_top_k
    
    print("="*80)
    print("Stage1 SGCLS 适配器")
    print("="*80)
    print(f"配置:")
    print(f"  输入文件: {args.input_file}")
    print(f"  物体分类结果: {args.obj_result_file}")
    print(f"  输出文件: {args.output_file}")
    print(f"  物体 Top-K: {OBJ_TOP_K}")
    print(f"  模型路径: {args.model_path}")
    print("="*80)
    
    # 检测GPU
    if not torch.cuda.is_available():
        print("❌ 错误: 未检测到CUDA设备")
        return
    
    total_gpus = torch.cuda.device_count()
    num_gpus = args.num_gpus if args.num_gpus else total_gpus
    num_gpus = min(num_gpus, total_gpus)
    
    print(f"\n🔍 检测到 {total_gpus} 个GPU，使用 {num_gpus} 个")
    
    # 加载物体分类结果
    obj_predictions = load_object_predictions(args.obj_result_file)
    
    # 加载输入数据
    print(f"\n📖 加载输入数据: {args.input_file}")
    with open(args.input_file, 'r') as f:
        data = json.load(f)
    
    total_images = len(data)
    print(f"   共 {total_images} 张图片")
    
    # 数据分片
    data_shards = []
    images_per_gpu = math.ceil(total_images / num_gpus)
    for i in range(num_gpus):
        start_idx = i * images_per_gpu
        end_idx = min((i + 1) * images_per_gpu, total_images)
        shard = data[start_idx:end_idx]
        data_shards.append(shard)
        print(f"   GPU {i}: {len(shard)} 张图片")
    
    # 创建共享字典和队列
    manager = Manager()
    predicate_vectors_dict = manager.dict()
    # 使用 manager.Queue() 替代普通 Queue，避免缓冲区大小限制导致的阻塞
    result_queue = manager.Queue()
    progress_queue = manager.Queue()
    
    # 启动多进程
    print(f"\n🚀 开始多GPU并行推理...")
    processes = []
    for gpu_id in range(num_gpus):
        if len(data_shards[gpu_id]) > 0:
            p = Process(
                target=process_data_shard_sgcls,
                args=(gpu_id, data_shards[gpu_id], obj_predictions, args.model_path, _attn_type,
                      predicate_vectors_dict, result_queue, progress_queue)
            )
            p.start()
            processes.append(p)
    
    # 收集结果
    all_results = {}
    completed_gpus = set()
    progress_messages = {}

    import time
    last_print_time = time.time()
    print_interval = 0.5  # 每0.5秒打印一次进度

    def print_progress():
        """从 progress_queue 取出所有消息并打印（不依赖 empty()）"""
        updated = False
        while True:
            try:
                gid, message = progress_queue.get_nowait()
                progress_messages[gid] = message
                updated = True
            except Exception:
                break
        if updated:
            for gid in range(num_gpus):
                if gid in progress_messages:
                    print(f"   {progress_messages[gid]}", flush=True)

    print("\n📈 推理进度:")
    while len(completed_gpus) < len(processes):
        current_time = time.time()

        # 每0.5秒固定触发进度打印，不依赖 empty()
        if current_time - last_print_time >= print_interval:
            print_progress()
            last_print_time = current_time

        try:
            result = result_queue.get(timeout=0.1)
            if 'error' in result:
                print(f"\n❌ {result['error']}", flush=True)
                completed_gpus.add(result['gpu_id'])
            else:
                all_results[result['gpu_id']] = result
                completed_gpus.add(result['gpu_id'])
                print(f"\n   ✅ GPU {result['gpu_id']} 完成", flush=True)
        except QueueEmpty:
            pass

    # 最后再取一次剩余进度
    print_progress()
    
    for p in processes:
        p.join()

    # 关闭 Manager 以避免资源泄漏警告
    manager.shutdown()

    print("\n✅ 所有GPU处理完成，正在合并结果...")
    
    # 合并结果
    per_image_candidates = {}
    all_relations_info = []
    
    for gpu_id in sorted(all_results.keys()):
        result = all_results[gpu_id]
        if 'error' in result:
            continue
        
        for image_id, candidates in result['per_image_candidates'].items():
            per_image_candidates[image_id] = candidates
        
        all_relations_info.extend(result['all_relations_info'])
    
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
                subject_id = cand.get('subject_id')
                object_id = cand.get('object_id')
                key = (subject_id, object_id, cand['gt_predicate'])
                if key not in gt_relations_set:
                    gt_relations_set.add(key)
                    gt_relations_list.append({
                        'subject_id': subject_id,
                        'object_id': object_id,
                        'gt_predicate': cand['gt_predicate']
                    })
        
        image_relation_idx_map = {}
        for rel_info in gt_relations_list:
            key = (rel_info['subject_id'], rel_info['object_id'], rel_info['gt_predicate'])
            image_relation_idx_map[key] = global_relation_idx
            
            all_relations_info.append({
                'relation_idx': global_relation_idx,
                'image_id': image_id,
                'image_relation_idx': image_relation_idx,
                'subject_id': rel_info['subject_id'],
                'object_id': rel_info['object_id'],
                'gt_predicate': rel_info['gt_predicate']
            })
            global_relation_idx += 1
            image_relation_idx += 1
        
        for cand in candidates:
            if cand['has_gt'] and cand['gt_predicate']:
                subject_id = cand.get('subject_id')
                object_id = cand.get('object_id')
                key = (subject_id, object_id, cand['gt_predicate'])
                if key in image_relation_idx_map:
                    rel_idx = image_relation_idx_map[key]
                    cand['relation_idx'] = rel_idx
                    cand['global_relation_idx'] = rel_idx
    
    # 计算指标
    print("\n📊 计算评估指标...")
    
    total_recall = 0.0
    valid_images = 0
    
    for image_id, candidates in per_image_candidates.items():
        img_result = calculate_recall_at_k_per_image(candidates, k=50)
        total_recall += img_result['recall@k']
        valid_images += 1
    
    avg_recall = total_recall / valid_images if valid_images > 0 else 0.0
    
    print(f"\n{'='*80}")
    print("SGCLS Stage1 评估结果")
    print(f"{'='*80}")
    print(f"平均 Recall@50: {avg_recall:.4f} ({avg_recall*100:.2f}%)")
    print(f"总图片数: {valid_images}")
    print(f"{'='*80}")
    
    # 保存结果
    print(f"\n💾 保存结果到: {args.output_file}")
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    output_data = {
        'summary': {
            'evaluation_method': 'sgcls_stage1',
            'framework': 'ms-swift',
            'model_path': args.model_path,
            'obj_top_k': OBJ_TOP_K,
            'avg_recall@50': avg_recall,
            'total_images': valid_images,
            'total_relations': len(all_relations_info),
        },
        'per_image_candidates': per_image_candidates,
        'all_relations': all_relations_info,
    }
    
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print("✅ 完成!")


if __name__ == "__main__":
    try:
        import multiprocessing
        if multiprocessing.get_start_method(allow_none=True) != 'spawn':
            multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()
