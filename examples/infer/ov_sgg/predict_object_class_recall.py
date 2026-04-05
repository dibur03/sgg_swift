"""
VG150 物体分类（裁切图 + Embedding 相似度预测）
对每张图中每个物体的 bbox 从整图裁切后传入，用「图中是什么」类 query 编码裁切图，
与 VG150 类别做相似度匹配，预测类别并计算准确率与召回率。
使用 ms-swift 的 TransformersEngine + InferRequest 进行推理（与 predict_scene_graph_recall_stage1.py 一致）。
"""

# 多进程 + 多 GPU 时禁用 PyTorch Inductor 编译，避免 compile_worker fork 导致 OOM (Errno 12)
import os
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCH_INDUCTOR_DISABLE", "1")

import json
import torch
from PIL import Image
import os
import sys
import math
import argparse
from multiprocessing import Process, Queue, Manager

# 添加 ms-swift 根目录到 Python 路径（与 predict_scene_graph_recall_stage1.py 一致）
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
    print("\n" + "=" * 80)
    print("注意力机制配置")
    print("=" * 80)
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
            print("   降级使用: Eager Attention")
            return "eager"
    print("=" * 80 + "\n")


_attn_type = configure_attention_backend()


# 默认路径
DEFAULT_INPUT_FILE = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json"
DEFAULT_OUTPUT_FILE = "/public/home/xiaojw2025/ms-swift/examples/infer/ov_sgg/object_class_recall_results.json"
DEFAULT_VG150_DICT = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/VG-SGG-dicts-novel-base.json"
DEFAULT_MODEL_PATH = "/public/home/xiaojw2025/.cache/modelscope/hub/models/Qwen/Qwen3-VL-Embedding-2B"

# 物体分类 query：传入裁切图时使用，询问图中是什么
# OBJECT_CLS_QUERY_TEXT = "What is the main object centered in this cropped image?"
OBJECT_CLS_QUERY_TEXT = "What is being included in this cropped image?"
# 目标段（类别向量）表述模板：每个类别用多个模板生成多句，取 embedding 平均后 L2 归一化
CLASS_TEXT_TEMPLATES = [
    "The main object in this image is {}.",
    "A {} is included in this image.",
    "This is a cropped photo of a {}.",
    "{}",
    "{} is the main object in this image."
]


def format_bbox_as_special_token(bbox, normalize=True, original_width=1024, original_height=1024):
    """将边界框转换为 Qwen2-VL/Qwen3-VL 的 special token 格式，与 stage1 一致。"""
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


def load_vg150_class_names(vg150_dict_path, exclude_background=True):
    """
    从 VG-SGG-dicts-novel-base.json 加载类别名列表。
    返回 (class_names, label_to_idx)，class_names 为有序列表，用于与预计算向量一一对应。
    """
    with open(vg150_dict_path, 'r', encoding='utf-8') as f:
        d = json.load(f)
    label_to_idx = d["label_to_idx"]
    if exclude_background:
        class_names = [k for k in label_to_idx if k != "__background__"]
        # 保持与 idx 一致顺序（1..150）
        class_names = sorted(class_names, key=lambda x: label_to_idx[x])
    else:
        class_names = sorted(label_to_idx.keys(), key=lambda x: label_to_idx[x])
    return class_names, label_to_idx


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


def crop_bbox_from_image(image_path, bbox, orig_width, orig_height, expand_ratio=0.1):
    """
    从整图中按 bbox 裁剪区域，返回 PIL Image。
    bbox: [x1, y1, x2, y2]，可为浮点；会向外拓展 expand_ratio（默认 10%），遇边界则不拓展，再 clamp 并裁切。
    """
    if not os.path.exists(image_path):
        return None
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        x1, y1, x2, y2 = bbox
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
        return img.crop((x1, y1, x2, y2))
    return None


def crop_bbox_from_pil(image_obj, bbox, expand_ratio=0.1):
    """
    从 PIL 整图中按 bbox 裁剪区域，返回 PIL Image。
    bbox: [x1, y1, x2, y2]，可为浮点；会向外拓展 expand_ratio（默认 10%），遇边界则不拓展，再 clamp 并裁切。
    """
    if image_obj is None:
        return None
    w, h = image_obj.size
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
        return None
    x1, y1, x2, y2 = bbox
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


def precompute_class_vectors(engine, class_names, text_templates=None, progress_queue=None, gpu_id=None):
    """
    预计算 VG150 类别向量 [num_classes, hidden_dim]。
    对每个类别，用多个模板生成多句话，分别提取 embedding，求平均后 L2 归一化，作为该类别最终向量。
    """
    if text_templates is None:
        text_templates = CLASS_TEXT_TEMPLATES
    num_templates = len(text_templates)
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 开始预计算类别向量 ({len(class_names)} 类 x {num_templates} 模板)..."))
    infer_requests = []
    for class_name in class_names:
        for template in text_templates:
            class_text = template.format(class_name)
            infer_requests.append(InferRequest(messages=[{
                'role': 'user',
                'content': class_text
            }]))
    resp_list = engine.infer(infer_requests)
    vectors = []
    for i, class_name in enumerate(class_names):
        # 取该类别对应的 num_templates 个 embedding
        embs = []
        for t in range(num_templates):
            idx = i * num_templates + t
            emb = torch.tensor(resp_list[idx].data[0].embedding, dtype=torch.float32)
            embs.append(emb)
        # 求平均
        avg_emb = torch.stack(embs, dim=0).mean(dim=0)
        # L2 归一化
        avg_emb = avg_emb / (avg_emb.norm(p=2) + 1e-8)
        vectors.append(avg_emb.unsqueeze(0))
    out = torch.cat(vectors, dim=0)
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 类别向量预计算完成 shape={out.shape}"))
    return out


def predict_object_class(engine, image_obj, bbox, orig_width, orig_height,
                         class_vectors, class_names, query_text, expand_ratio=0.1):
    """
    对单个物体：从整图按 bbox 裁切后传入，query 仅用 query_text（如「图中是什么」），与 class_vectors 算相似度 -> argmax 得预测类别。
    image_obj: PIL Image（整图），在函数内裁切后只传裁切图给模型。expand_ratio: bbox 向外拓展比例（默认 10%）。
    返回 (pred_class_name, similarity_scores_dict 或 None)。
    """
    cropped = crop_bbox_from_pil(image_obj, bbox, expand_ratio=expand_ratio)
    if cropped is None:
        return None, None
    infer_request = InferRequest(
        messages=[{'role': 'user', 'content': query_text}],
        images=[cropped]
    )
    resp_list = engine.infer([infer_request])
    qry_embedding = torch.tensor(resp_list[0].data[0].embedding)
    scores = []
    for i in range(len(class_names)):
        similarity = (qry_embedding * class_vectors[i]).sum()
        scores.append(similarity.item())
    pred_idx = int(torch.tensor(scores).argmax().item())
    pred_class = class_names[pred_idx]
    score_dict = {class_names[i]: scores[i] for i in range(len(class_names))}
    return pred_class, score_dict


def split_data_shard(data_shard, num_workers):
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
        chunks.append(data_shard[start:end] if start < total else [])
    return chunks


def process_data_shard_object_cls(gpu_id, data_shard, model_path, attn_impl,
                                  class_vectors_dict, class_names, query_text,
                                  class_text_templates, expand_ratio, result_queue, progress_queue, worker_id=None):
    """
    在指定 GPU 上处理数据分片，使用 TransformersEngine（与 stage1 一致）。
    主进程在 spawn 前已为该进程设置 CUDA_VISIBLE_DEVICES=gpu_id，故本进程内仅见 1 张卡，使用 device 0 即可。
    """
    # 本进程仅可见一张卡（由父进程设置 CUDA_VISIBLE_DEVICES），故用 device 0
    device_id_in_process = 0
    worker_str = f"Worker{worker_id}" if worker_id is not None else ""
    gpu_worker_str = f"GPU{gpu_id}" + (f" {worker_str}" if worker_id is not None else "")

    try:
        if worker_id is not None:
            progress_queue.put((gpu_id, f"{gpu_worker_str}: 加载模型..."))
        engine = TransformersEngine(
            model_path,
            task_type='embedding',
            torch_dtype=torch.float16,
            attn_impl=attn_impl,
            device_map={'': device_id_in_process}
        )

        predicate_key = f"{gpu_id}_worker{worker_id}" if worker_id is not None else str(gpu_id)
        if predicate_key not in class_vectors_dict:
            class_vectors = precompute_class_vectors(
                engine, class_names, text_templates=class_text_templates,
                progress_queue=progress_queue, gpu_id=gpu_id
            )
            class_vectors_dict[predicate_key] = class_vectors.cpu()
        else:
            class_vectors = class_vectors_dict[predicate_key]

        progress_queue.put((gpu_id, f"{gpu_worker_str}: 开始处理 {len(data_shard)} 张图片"))
        all_predictions = []
        total_objs = 0
        for img_idx, img_data in enumerate(data_shard):
            image_id = img_data.get('image_id', img_idx)
            image_path = img_data['image_path']
            objects = img_data.get('objects', [])
            if not os.path.exists(image_path):
                progress_queue.put((gpu_id, f"⚠️  {gpu_worker_str}: 图像不存在 {image_path}"))
                continue
            with Image.open(image_path) as img:
                image_obj = img.copy().convert("RGB")
                orig_w, orig_h = img.size
            for obj in objects:
                bbox = obj.get('bbox')
                gt_class = obj.get('class_name')
                if not bbox or gt_class is None:
                    continue
                pred_class, score_dict = predict_object_class(
                    engine, image_obj, bbox, orig_w, orig_h,
                    class_vectors, class_names, query_text, expand_ratio=expand_ratio
                )
                if pred_class is None:
                    continue
                # GT 标签在 150 类按相似度降序排序后的排名（1-based）
                sorted_by_score = sorted(class_names, key=lambda c: score_dict.get(c, float('-inf')), reverse=True)
                gt_rank = (sorted_by_score.index(gt_class) + 1) if gt_class in score_dict else None
                all_predictions.append({
                    'image_id': image_id,
                    'image_path': image_path,
                    'obj_id': f"{image_id}_{obj.get('id')}",  # 复合 key 避免跨图 obj_id 冲突
                    'gt_class': gt_class,
                    'pred_class': pred_class,
                    'score_dict': score_dict,  # 保存所有类别的分数，供后续 Top-K 分析
                    'correct': (pred_class == gt_class),
                    'gt_rank': gt_rank,
                })
                total_objs += 1
            if (img_idx + 1) % 10 == 0 or img_idx == len(data_shard) - 1:
                progress_queue.put((gpu_id, f"{gpu_worker_str}: 已处理 {img_idx + 1}/{len(data_shard)} 张, 物体数 {total_objs}"))

        result_queue.put({
            'gpu_id': gpu_id,
            'worker_id': worker_id,
            'predictions': all_predictions,
        })
        progress_queue.put((gpu_id, f"✅ {gpu_worker_str}: 完成"))
    except Exception as e:
        import traceback
        result_queue.put({
            'gpu_id': gpu_id,
            'worker_id': worker_id,
            'error': str(e) + "\n" + traceback.format_exc(),
        })
        progress_queue.put((gpu_id, f"❌ {gpu_worker_str}: {e}"))


def calculate_accuracy_and_recall(all_predictions, label_to_idx, top_k=3):
    """
    计算 Overall Accuracy、Per-class Recall、Mean Recall；
    以及 Top-K（默认 K=3）准确率与召回率：GT 出现在前 K 个预测中即算命中。
    """
    if not all_predictions:
        return {
            'accuracy': 0.0,
            'total': 0,
            'correct': 0,
            'per_class_recall': {},
            'per_class_total': {},
            'mean_recall': 0.0,
            'num_classes_with_gt': 0,
            'accuracy_top3': 0.0,
            'correct_top3': 0,
            'per_class_recall_top3': {},
            'mean_recall_top3': 0.0,
        }
    total = len(all_predictions)
    correct = sum(1 for p in all_predictions if p['correct'])
    accuracy = correct / total if total else 0.0

    # Top-K 命中：gt_rank <= K
    correct_topk = sum(1 for p in all_predictions if p.get('gt_rank') is not None and p['gt_rank'] <= top_k)
    accuracy_topk = correct_topk / total if total else 0.0

    # 按类别统计 GT 总数与正确数
    class_total = {}
    class_correct = {}
    class_correct_topk = {}
    for p in all_predictions:
        c = p['gt_class']
        class_total[c] = class_total.get(c, 0) + 1
        if p['correct']:
            class_correct[c] = class_correct.get(c, 0) + 1
        if p.get('gt_rank') is not None and p['gt_rank'] <= top_k:
            class_correct_topk[c] = class_correct_topk.get(c, 0) + 1
    per_class_recall = {}
    per_class_recall_topk = {}
    for c in class_total:
        per_class_recall[c] = class_correct.get(c, 0) / class_total[c] if class_total[c] else 0.0
        per_class_recall_topk[c] = class_correct_topk.get(c, 0) / class_total[c] if class_total[c] else 0.0
    valid_recalls = [per_class_recall[c] for c in per_class_recall]
    mean_recall = sum(valid_recalls) / len(valid_recalls) if valid_recalls else 0.0
    valid_recalls_topk = [per_class_recall_topk[c] for c in per_class_recall_topk]
    mean_recall_topk = sum(valid_recalls_topk) / len(valid_recalls_topk) if valid_recalls_topk else 0.0

    return {
        'accuracy': accuracy,
        'total': total,
        'correct': correct,
        'per_class_recall': per_class_recall,
        'per_class_total': class_total,
        'mean_recall': mean_recall,
        'num_classes_with_gt': len(per_class_recall),
        'accuracy_top3': accuracy_topk,
        'correct_top3': correct_topk,
        'per_class_recall_top3': per_class_recall_topk,
        'mean_recall_top3': mean_recall_topk,
    }


def main():
    parser = argparse.ArgumentParser(description='VG150 物体分类（bbox 裁剪 + 相似度预测）准确率与召回率')
    parser.add_argument('--input_file', type=str, default=DEFAULT_INPUT_FILE, help='输入 JSON（与场景图相同格式）')
    parser.add_argument('--output_file', type=str, default=DEFAULT_OUTPUT_FILE, help='输出结果 JSON')
    parser.add_argument('--vg150_dict', type=str, default=DEFAULT_VG150_DICT, help='VG-SGG-dicts-novel-base.json 路径')
    parser.add_argument('--model_path', type=str, default=DEFAULT_MODEL_PATH, help='Embedding 模型路径（与 stage1 一致）')
    parser.add_argument('--num_gpus', type=int, default=None, help='使用的 GPU 数（默认全部）。每卡 1 进程并行；若 OOM 可改为 1')
    parser.add_argument('--workers_per_gpu', type=int, default=1, help='每 GPU worker 数')
    parser.add_argument('--query_text', type=str, default=OBJECT_CLS_QUERY_TEXT, help='物体分类 query 文本')
    parser.add_argument('--class_text_templates_json', type=str, default=None,
                        help='类别向量模板列表 JSON 文件路径，{} 占位类别名；不指定则用默认 4 模板')
    parser.add_argument('--expand_ratio', type=float, default=0.1,
                        help='bbox 裁切时向外拓展比例，默认 0.1（10%%），遇边界则不拓展')
    args = parser.parse_args()

    model_path = args.model_path
    class_text_templates = CLASS_TEXT_TEMPLATES
    if args.class_text_templates_json and os.path.exists(args.class_text_templates_json):
        with open(args.class_text_templates_json, 'r', encoding='utf-8') as f:
            class_text_templates = json.load(f)
        print(f"\n📝 类别模板: 从 {args.class_text_templates_json} 加载 {len(class_text_templates)} 个")
    else:
        print(f"\n📝 类别模板: 使用默认 {len(class_text_templates)} 个")
    print(f"\n🤖 模型路径: {model_path}")

    num_gpus_to_use = args.num_gpus
    if num_gpus_to_use is None:
        num_gpus_to_use = os.environ.get('NUM_GPUS')
        num_gpus_to_use = int(num_gpus_to_use) if num_gpus_to_use else None
    if not torch.cuda.is_available():
        print("❌ 未检测到 CUDA")
        return
    total_gpus = torch.cuda.device_count()
    num_gpus = num_gpus_to_use if num_gpus_to_use is not None else total_gpus
    num_gpus = min(num_gpus, total_gpus)

    # 加载 VG150 类别
    if not os.path.exists(args.vg150_dict):
        print(f"❌ VG150 字典不存在: {args.vg150_dict}")
        return
    class_names, label_to_idx = load_vg150_class_names(args.vg150_dict, exclude_background=True)
    print(f"\n📖 VG150 类别数: {len(class_names)} (已排除 __background__)")

    # 加载数据
    print(f"📖 加载数据: {args.input_file}")
    with open(args.input_file, 'r') as f:
        data = json.load(f)
    total_images = len(data)
    total_objects = sum(len(img.get('objects', [])) for img in data)
    print(f"   图片数: {total_images}, 物体数: {total_objects}")

    # 分片
    images_per_gpu = math.ceil(total_images / num_gpus)
    data_shards = []
    for i in range(num_gpus):
        start_idx = i * images_per_gpu
        end_idx = min((i + 1) * images_per_gpu, total_images)
        data_shards.append(data[start_idx:end_idx])

    manager = Manager()
    class_vectors_dict = manager.dict()
    result_queue = Queue()
    progress_queue = Queue()

    workers_per_gpu = max(1, args.workers_per_gpu)
    worker_tasks = []
    for gpu_id in range(num_gpus):
        if len(data_shards[gpu_id]) == 0:
            continue
        if workers_per_gpu > 1:
            worker_shards = split_data_shard(data_shards[gpu_id], workers_per_gpu)
            for worker_id in range(workers_per_gpu):
                if len(worker_shards[worker_id]) > 0:
                    worker_tasks.append((gpu_id, worker_id, worker_shards[worker_id]))
        else:
            worker_tasks.append((gpu_id, None, data_shards[gpu_id]))

    print(f"\n🚀 每张卡起 1 个进程，共 {len(worker_tasks)} 个进程并行推理 (GPU 0-{num_gpus - 1})...")
    processes = []
    for gpu_id, worker_id, shard in worker_tasks:
        # 为该子进程设置仅可见当前 GPU，spawn 时子进程会继承当前环境，从而每卡独立、避免 OOM
        saved_cvd = os.environ.get('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        p = Process(
            target=process_data_shard_object_cls,
            args=(gpu_id, shard, model_path, _attn_type,
                  class_vectors_dict, class_names, args.query_text,
                  class_text_templates, args.expand_ratio, result_queue, progress_queue, worker_id),
        )
        p.start()
        if saved_cvd is not None:
            os.environ['CUDA_VISIBLE_DEVICES'] = saved_cvd
        else:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        processes.append(p)

    # 收集结果与进度
    all_predictions = []
    progress_messages = {}
    import time
    last_print = time.time()
    while any(p.is_alive() for p in processes):
        while not progress_queue.empty():
            try:
                gpu_id, msg = progress_queue.get_nowait()
                progress_messages[gpu_id] = msg
                if time.time() - last_print >= 0.5:
                    for gid in range(num_gpus):
                        if gid in progress_messages:
                            print(f"   {progress_messages[gid]}", flush=True)
                    last_print = time.time()
            except Exception:
                break
        try:
            result = result_queue.get(timeout=0.2)
            if 'error' in result:
                print(f"\n❌ {result['error']}")
            else:
                all_predictions.extend(result['predictions'])
        except Exception:
            pass

    for p in processes:
        p.join()

    # 收尾：取完 result_queue 中剩余的结果（避免子进程先结束导致漏收）
    while not result_queue.empty():
        try:
            result = result_queue.get_nowait()
            if 'error' not in result:
                all_predictions.extend(result.get('predictions', []))
            elif 'error' in result:
                print(f"\n❌ Worker 报错: {result['error'][:500]}...")
        except Exception:
            break

    # 显式关闭队列，避免退出时 resource_tracker 报 leaked semaphore
    try:
        result_queue.close()
        result_queue.join_thread()
    except Exception:
        pass
    try:
        progress_queue.close()
        progress_queue.join_thread()
    except Exception:
        pass

    # 关闭 Manager 进程
    try:
        manager.shutdown()
    except Exception:
        pass

    # 评估
    metrics = calculate_accuracy_and_recall(all_predictions, label_to_idx)
    # GT 排名统计（gt_rank=1 表示 GT 类相似度最高）
    gt_ranks = [p['gt_rank'] for p in all_predictions if p.get('gt_rank') is not None]
    mean_gt_rank = sum(gt_ranks) / len(gt_ranks) if gt_ranks else None
    median_gt_rank = sorted(gt_ranks)[len(gt_ranks) // 2] if gt_ranks else None

    print("\n" + "=" * 80)
    print("VG150 物体分类评估结果")
    print("=" * 80)
    print(f"Overall Accuracy (Top-1): {metrics['accuracy']:.4f} ({metrics['correct']}/{metrics['total']})")
    print(f"Mean Recall (Top-1, per class): {metrics['mean_recall']:.4f}")
    print(f"Overall Accuracy (Top-3): {metrics['accuracy_top3']:.4f} ({metrics['correct_top3']}/{metrics['total']})")
    print(f"Mean Recall (Top-3, per class): {metrics['mean_recall_top3']:.4f}")
    print(f"有 GT 的类别数: {metrics['num_classes_with_gt']}")
    if mean_gt_rank is not None:
        print(f"GT 标签平均排名 (1=最高): {mean_gt_rank:.2f}, 中位数: {median_gt_rank}")
    print("=" * 80)

    # 保存
    summary = {
        'accuracy': metrics['accuracy'],
        'total_objects': metrics['total'],
        'correct': metrics['correct'],
        'mean_recall': metrics['mean_recall'],
        'accuracy_top3': metrics['accuracy_top3'],
        'correct_top3': metrics['correct_top3'],
        'mean_recall_top3': metrics['mean_recall_top3'],
        'num_classes_with_gt': metrics['num_classes_with_gt'],
        'mean_gt_rank': mean_gt_rank,
        'median_gt_rank': median_gt_rank,
        'query_text': args.query_text,
        'class_text_templates': class_text_templates,
        'expand_ratio': args.expand_ratio,
        'vg150_dict': args.vg150_dict,
        'model_path': model_path,
    }
    output_data = {
        'summary': summary,
        'per_class_recall': metrics['per_class_recall'],
        'per_class_recall_top3': metrics['per_class_recall_top3'],
        'per_class_total': metrics.get('per_class_total', {}),
        'predictions': all_predictions,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)) or '.', exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"\n💾 结果已保存: {args.output_file}")

    # 按 recall 排序打印部分类别
    sorted_recall = sorted(metrics['per_class_recall'].items(), key=lambda x: x[1], reverse=True)
    print("\nPer-class Recall (Top-10 / Bottom-10):")
    for i, (cls, rec) in enumerate(sorted_recall[:10], 1):
        tot = metrics.get('per_class_total', {}).get(cls, 0)
        print(f"  {i:2d}. {cls:20s} R={rec:.4f} (n={tot})")
    if len(sorted_recall) > 10:
        print("  ...")
        for i, (cls, rec) in enumerate(sorted_recall[-10:], 1):
            tot = metrics.get('per_class_total', {}).get(cls, 0)
            print(f"  {i:2d}. {cls:20s} R={rec:.4f} (n={tot})")


if __name__ == "__main__":
    try:
        import multiprocessing
        if multiprocessing.get_start_method(allow_none=True) != 'spawn':
            multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()
