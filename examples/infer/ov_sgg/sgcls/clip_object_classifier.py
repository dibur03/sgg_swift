"""
CLIP 物体分类器 — 对齐 RAHP 的文本引导分类方法

RAHP 使用 GLIP (text-guided dot-product classification) 对 GT 框进行物体分类。
本脚本用 CLIP 实现同样的方法：
  1. 对 VG150 的 150 个物体类别生成文本嵌入（多模板集成）
  2. 对每个 GT 框裁剪图像区域，提取视觉嵌入
  3. 用 cos similarity 匹配最优类别
  4. 输出与 stage0_object_class_results.json 相同格式

用法:
  conda activate qwen  # 或 pytorch，需要 torch + transformers
  pip install open_clip_torch  # 推荐，精度更高
  python clip_object_classifier.py [--model_name ...] [--batch_size ...]
"""

import json
import os
import argparse
import time
from typing import List, Dict, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# ==================== VG150 物体类别 (150 类, 不含 __background__) ====================
VG150_CATEGORIES = [
    "airplane", "animal", "arm", "bag", "banana", "basket", "beach", "bear",
    "bed", "bench", "bike", "bird", "board", "boat", "book", "boot", "bottle",
    "bowl", "box", "boy", "branch", "building", "bus", "cabinet", "cap", "car",
    "cat", "chair", "child", "clock", "coat", "counter", "cow", "cup", "curtain",
    "desk", "dog", "door", "drawer", "ear", "elephant", "engine", "eye", "face",
    "fence", "finger", "flag", "flower", "food", "fork", "fruit", "giraffe",
    "girl", "glass", "glove", "guy", "hair", "hand", "handle", "hat", "head",
    "helmet", "hill", "horse", "house", "jacket", "jean", "kid", "kite", "lady",
    "lamp", "laptop", "leaf", "leg", "letter", "light", "logo", "man", "men",
    "motorcycle", "mountain", "mouth", "neck", "nose", "number", "orange", "pant",
    "paper", "paw", "people", "person", "phone", "pillow", "pizza", "plane",
    "plant", "plate", "player", "pole", "post", "pot", "racket", "railing",
    "rock", "roof", "room", "screen", "seat", "sheep", "shelf", "shirt", "shoe",
    "short", "sidewalk", "sign", "sink", "skateboard", "ski", "skier", "sneaker",
    "snow", "sock", "stand", "street", "surfboard", "table", "tail", "tie",
    "tile", "tire", "toilet", "towel", "tower", "track", "train", "tree",
    "truck", "trunk", "umbrella", "vase", "vegetable", "vehicle", "wave", "wheel",
    "window", "windshield", "wing", "wire", "woman", "zebra"
]

PROMPT_TEMPLATES = [
    "a photo of a {}",
    "a photo of the {}",
    "a {} in the scene",
    "there is a {} in the image",
    "a bright photo of a {}",
    "a photo of a small {}",
    "a photo of a large {}",
]

# ==================== 默认路径 ====================
DATASET_DIR = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150"
OUTPUT_DIR = "/public/home/xiaojw2025/Data/sgcls_results"
DEFAULT_INPUT = f"{DATASET_DIR}/test_2000_images.json"
DEFAULT_OUTPUT = f"{OUTPUT_DIR}/stage0_clip_object_class_results.json"


# ==================== 模型加载 ====================

def load_open_clip(model_name: str, device: str):
    """加载 open_clip 模型（推荐，精度更高）"""
    import open_clip
    model_map = {
        "ViT-L-14": ("ViT-L-14", "openai"),
        "ViT-L-14-336": ("ViT-L-14-336", "openai"),
        "ViT-B-32": ("ViT-B-32", "openai"),
        "ViT-B-16": ("ViT-B-16", "openai"),
        "ViT-H-14": ("ViT-H-14", "laion2b_s32b_b79k"),
        "ViT-bigG-14": ("ViT-bigG-14", "laion2b_s39b_b160k"),
        "EVA02-L-14-336": ("EVA02-L-14-336", "merged2b_s6b_b61k"),
    }
    if model_name in model_map:
        arch, pretrained = model_map[model_name]
    else:
        parts = model_name.split("/", 1)
        arch = parts[0]
        pretrained = parts[1] if len(parts) > 1 else "openai"

    print(f"  加载 open_clip: arch={arch}, pretrained={pretrained}")
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained, device=device)
    tokenizer = open_clip.get_tokenizer(arch)
    model.eval()
    return model, preprocess, tokenizer, "open_clip"


def load_transformers_clip(model_name: str, device: str):
    """加载 transformers CLIP 模型（备选）"""
    from transformers import CLIPModel, CLIPProcessor
    hf_map = {
        "ViT-L-14": "openai/clip-vit-large-patch14",
        "ViT-L-14-336": "openai/clip-vit-large-patch14-336",
        "ViT-B-32": "openai/clip-vit-base-patch32",
        "ViT-B-16": "openai/clip-vit-base-patch16",
    }
    hf_name = hf_map.get(model_name, model_name)
    print(f"  加载 transformers CLIP: {hf_name}")
    model = CLIPModel.from_pretrained(hf_name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(hf_name)
    return model, processor, None, "transformers"


def load_model(model_name: str, device: str, backend: str = "auto"):
    """
    自动选择后端加载 CLIP 模型。
    backend: 'auto' | 'open_clip' | 'transformers'
    """
    if backend == "auto":
        try:
            return load_open_clip(model_name, device)
        except ImportError:
            print("  open_clip 不可用，使用 transformers 后端")
            return load_transformers_clip(model_name, device)
    elif backend == "open_clip":
        return load_open_clip(model_name, device)
    else:
        return load_transformers_clip(model_name, device)


# ==================== 文本嵌入预计算 ====================

@torch.no_grad()
def precompute_text_embeddings(
    model, tokenizer_or_processor, categories: List[str],
    templates: List[str], device: str, model_type: str,
) -> torch.Tensor:
    """
    多模板集成：对每个类别生成多个文本描述，取平均嵌入后 L2 归一化。
    返回 (n_categories, embed_dim) 的文本嵌入矩阵。
    """
    print(f"  预计算文本嵌入: {len(categories)} 类别 × {len(templates)} 模板")
    all_embeds = []

    for cat in categories:
        texts = [t.format(cat) for t in templates]

        if model_type == "open_clip":
            import open_clip
            tokens = tokenizer_or_processor(texts).to(device)
            embeds = model.encode_text(tokens)
        else:
            inputs = tokenizer_or_processor.tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(device)
            embeds = model.get_text_features(**inputs)

        embeds = F.normalize(embeds, dim=-1)
        mean_embed = embeds.mean(dim=0)
        mean_embed = F.normalize(mean_embed, dim=-1)
        all_embeds.append(mean_embed)

    text_embeds = torch.stack(all_embeds, dim=0)  # (150, dim)
    print(f"  文本嵌入: shape={text_embeds.shape}")
    return text_embeds


# ==================== 图像裁剪 ====================

def crop_objects(image: Image.Image, objects: List[Dict], box_expand: float = 0.1) -> List[Image.Image]:
    """
    从图像中裁剪物体区域。
    box_expand: 框扩展比例（上下左右各扩展），提供上下文信息。
    """
    w, h = image.size
    crops = []
    for obj in objects:
        bbox = obj['bbox']  # [x1, y1, x2, y2]
        x1, y1, x2, y2 = bbox

        bw = x2 - x1
        bh = y2 - y1
        pad_x = bw * box_expand
        pad_y = bh * box_expand

        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)

        crop = image.crop((cx1, cy1, cx2, cy2))
        if crop.size[0] < 1 or crop.size[1] < 1:
            crop = image
        crops.append(crop)
    return crops


# ==================== 批量推理 ====================

@torch.no_grad()
def classify_crops_batch(
    model, preprocess_or_processor, crops: List[Image.Image],
    text_embeds: torch.Tensor, categories: List[str],
    device: str, model_type: str, batch_size: int = 64,
) -> List[Dict[str, float]]:
    """
    批量对裁剪图像做 CLIP 分类。
    返回每个 crop 的 {category: similarity_score} 字典列表。
    """
    all_scores = []

    for i in range(0, len(crops), batch_size):
        batch_crops = crops[i:i + batch_size]

        if model_type == "open_clip":
            batch_tensors = torch.stack([preprocess_or_processor(c) for c in batch_crops]).to(device)
            image_embeds = model.encode_image(batch_tensors)
        else:
            inputs = preprocess_or_processor.image_processor(images=batch_crops, return_tensors="pt").to(device)
            image_embeds = model.get_image_features(**inputs)

        image_embeds = F.normalize(image_embeds, dim=-1)
        sims = image_embeds @ text_embeds.T  # (batch, n_categories)

        for j in range(sims.shape[0]):
            score_dict = {}
            for k, cat in enumerate(categories):
                score_dict[cat] = sims[j, k].item()
            all_scores.append(score_dict)

    return all_scores


# ==================== 主流程 ====================

def main():
    parser = argparse.ArgumentParser(description="CLIP 物体分类器 (RAHP 方法对齐)")
    parser.add_argument("--input_file", type=str, default=DEFAULT_INPUT,
                        help="VG150 测试数据 JSON")
    parser.add_argument("--output_file", type=str, default=DEFAULT_OUTPUT,
                        help="输出文件路径")
    parser.add_argument("--model_name", type=str, default="ViT-L-14",
                        help="CLIP 模型名 (推荐: ViT-L-14, ViT-L-14-336, ViT-H-14, EVA02-L-14-336)")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "open_clip", "transformers"],
                        help="模型加载后端")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="每批处理的裁剪区域数")
    parser.add_argument("--box_expand", type=float, default=0.15,
                        help="GT 框扩展比例 (0.0=不扩展, 0.15=上下左右各扩 15%%)")
    parser.add_argument("--device", type=str, default="auto",
                        help="设备 (auto/cuda/cpu)")
    parser.add_argument("--templates", type=str, default="ensemble",
                        choices=["ensemble", "simple"],
                        help="文本模板策略: ensemble=7模板集成, simple=单模板")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    templates = PROMPT_TEMPLATES if args.templates == "ensemble" else ["a photo of a {}"]

    print("=" * 70)
    print("CLIP 物体分类器 (对齐 RAHP 文本引导分类方法)")
    print("=" * 70)
    print(f"  模型:     {args.model_name}")
    print(f"  后端:     {args.backend}")
    print(f"  设备:     {device}")
    print(f"  批大小:   {args.batch_size}")
    print(f"  框扩展:   {args.box_expand}")
    print(f"  模板策略: {args.templates} ({len(templates)} 个模板)")
    print(f"  输入:     {args.input_file}")
    print(f"  输出:     {args.output_file}")
    print("=" * 70)

    # 1. 加载模型
    print("\n[1/4] 加载 CLIP 模型")
    model, preprocess_or_processor, tokenizer, model_type = load_model(args.model_name, device, args.backend)
    print(f"  模型类型: {model_type}")

    # 2. 预计算文本嵌入
    print("\n[2/4] 预计算 VG150 类别文本嵌入")
    tok = tokenizer if model_type == "open_clip" else preprocess_or_processor
    text_embeds = precompute_text_embeddings(model, tok, VG150_CATEGORIES, templates, device, model_type)

    # 3. 加载数据并推理
    print(f"\n[3/4] 加载数据并推理")
    with open(args.input_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    print(f"  {len(test_data)} 张图片")

    predictions = []
    total_objects = 0
    correct_top1 = 0
    correct_top3 = 0
    start_time = time.time()

    for img_data in tqdm(test_data, desc="  推理中"):
        image_id = img_data['image_id']
        image_path = img_data['image_path']
        objects = img_data.get('objects', [])

        if not objects:
            continue

        if not os.path.exists(image_path):
            print(f"  [WARN] 图片不存在: {image_path}")
            continue

        image = Image.open(image_path).convert("RGB")
        crops = crop_objects(image, objects, box_expand=args.box_expand)

        score_dicts = classify_crops_batch(
            model, preprocess_or_processor, crops, text_embeds,
            VG150_CATEGORIES, device, model_type, args.batch_size,
        )

        for idx, (obj, score_dict) in enumerate(zip(objects, score_dicts)):
            gt_class = obj.get('class_name', '')
            sorted_scores = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)
            pred_class = sorted_scores[0][0]
            top3_classes = [s[0] for s in sorted_scores[:3]]

            total_objects += 1
            if pred_class == gt_class:
                correct_top1 += 1
            if gt_class in top3_classes:
                correct_top3 += 1

            predictions.append({
                'obj_id': f"{image_id}_{obj['id']}",
                'image_id': image_id,
                'gt_class': gt_class,
                'pred_class': pred_class,
                'score_dict': score_dict,
            })

    elapsed = time.time() - start_time
    acc_top1 = correct_top1 / total_objects if total_objects else 0
    acc_top3 = correct_top3 / total_objects if total_objects else 0

    print(f"\n  推理完成: {elapsed:.1f}s, {total_objects/elapsed:.1f} obj/s")
    print(f"  Top-1 准确率: {acc_top1:.4f} ({acc_top1*100:.2f}%)")
    print(f"  Top-3 准确率: {acc_top3:.4f} ({acc_top3*100:.2f}%)")

    # 4. 保存结果
    print(f"\n[4/4] 保存结果")
    output_data = {
        'summary': {
            'accuracy': acc_top1,
            'accuracy_top3': acc_top3,
            'total_objects': total_objects,
            'model': args.model_name,
            'backend': model_type,
            'box_expand': args.box_expand,
            'templates': args.templates,
            'elapsed_seconds': elapsed,
        },
        'predictions': predictions,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)) or '.', exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False)

    print(f"  已保存: {args.output_file}")
    print(f"  ({len(predictions)} 个物体预测)")
    print("=" * 70)

    # 5. 用此结果运行评估
    print(f"\n下一步: 用此结果运行 RAHP 对齐版评估器:")
    print(f"  python sgcls_evaluator_rahp.py --obj_file {args.output_file}")
    print("=" * 70)


if __name__ == '__main__':
    main()
