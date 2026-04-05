"""
SGCLS Recall@100 效果瓶颈诊断脚本

分析 Recall@100 效果不佳的三大主因：
1. 物体检测瓶颈：Stage0 预测错误导致 GT triple 分数被压低
2. GT pair 过滤过多：过滤流水线损失太多 GT，候选池总量不足
3. 非 GT triple 占比过高：GT 在排序中被非 GT 压制

Usage:
    python diagnose_recall_bottleneck.py \
        --gt_file /path/to/test_2000_images.json \
        --obj_file /path/to/stage0_object_class_results.json \
        --rel_file /path/to/stage3_final_relation_results.json \
        --distance_filter_file /path/to/filtered_pairs_2000_01.json \
        --stage1_file /path/to/stage1_sgcls_relation_results.json \
        --k 100 \
        --output /path/to/diagnosis_report.json
"""

import json
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Any
import os
import numpy as np

# Base 和 Novel 类谓词分类映射
PREDICATE_CATEGORY_MAPPING = {
    "above": "base", "across": "novel", "against": "base", "along": "novel", "and": "novel",
    "at": "base", "attached to": "base", "behind": "base", "belonging to": "base", "between": "base",
    "carrying": "base", "covered in": "base", "covering": "base", "eating": "novel", "flying in": "novel",
    "for": "base", "from": "base", "growing on": "novel", "hanging from": "base", "has": "base",
    "holding": "base", "in": "base", "in front of": "base", "laying on": "novel", "looking at": "base",
    "lying on": "novel", "made of": "base", "mounted on": "novel", "near": "base", "of": "base",
    "on": "base", "on back of": "novel", "over": "base", "painted on": "novel", "parked on": "base",
    "part of": "novel", "playing": "base", "riding": "base", "says": "novel", "sitting on": "base",
    "standing on": "base", "to": "base", "under": "base", "using": "novel", "walking in": "novel",
    "walking on": "base", "watching": "base", "wearing": "base", "wears": "base", "with": "base"
}

# ==================== 默认路径配置 ====================
DATASET_DIR = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150"
OUTPUT_BASE_DIR = "/public/home/xiaojw2025/Data/sgcls_results"

DEFAULT_INPUT_FILE = f"{DATASET_DIR}/test_2000_images.json"
DEFAULT_OBJ_FILE = f"{OUTPUT_BASE_DIR}/stage0_object_class_results.json"
DEFAULT_REL_FILE = f"{OUTPUT_BASE_DIR}/stage3_final_relation_results_15c30_nomentionobject_withimg_v2.json"
DEFAULT_DISTANCE_FILTER_FILE = f"{DATASET_DIR}/filtered_pairs_2000_01.json"
DEFAULT_STAGE1_FILE = f"{OUTPUT_BASE_DIR}/stage1_sgcls_relation_results_15c30_nomentionobject_v2.json"


def load_json(path: str) -> Dict:
    """加载 JSON 文件"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_object_predictions(obj_result_file: str, topk: int = 3) -> Dict[str, List[Tuple[str, float]]]:
    """加载物体分类结果"""
    print(f"📖 加载物体分类结果: {obj_result_file}")
    obj_data = load_json(obj_result_file)
    obj_predictions = {}

    for pred in obj_data.get('predictions', []):
        image_id = pred.get('image_id')
        obj_id = pred.get('obj_id')
        if obj_id is None:
            continue
        key = str(obj_id) if (isinstance(obj_id, str) and '_' in str(obj_id)) else f"{image_id}_{obj_id}"
        score_dict = pred.get('score_dict', {})
        if not score_dict:
            continue
        sorted_scores = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)[:topk]
        obj_predictions[key] = sorted_scores

    print(f"   ✓ 加载了 {len(obj_predictions)} 个物体的 Top-{topk} 预测")
    return obj_predictions


def load_relation_predictions(rel_result_file: str) -> Dict[Tuple[str, str, str], List[Dict]]:
    """加载关系预测结果"""
    print(f"📖 加载关系预测结果: {rel_result_file}")
    rel_data = load_json(rel_result_file)
    pair_predictions = defaultdict(list)

    if 'per_image_all_candidates' in rel_data:
        candidates_dict = rel_data['per_image_all_candidates']
    elif 'per_image_candidates' in rel_data:
        candidates_dict = rel_data['per_image_candidates']
    else:
        raise ValueError(f"无法识别的关系预测结果格式: {rel_result_file}")

    for image_id, candidates in candidates_dict.items():
        pair_candidates = defaultdict(list)
        for cand in candidates:
            subj_id = str(cand.get('subject_id', ''))
            obj_id = str(cand.get('object_id', ''))
            predicate = cand.get('predicted_predicate', '')
            similarity = cand.get('similarity', 0.0)
            if not subj_id or not obj_id:
                continue
            pair_key = (str(image_id), subj_id, obj_id)
            pair_candidates[pair_key].append({
                'predicate': predicate,
                'similarity': similarity,
                'has_gt': cand.get('has_gt', False),
                'gt_predicate': cand.get('gt_predicate'),
                'gt_predicates': cand.get('gt_predicates', []),
                'subject': cand.get('subject'),
                'object': cand.get('object'),
            })
        for pair_key, preds in pair_candidates.items():
            pair_predictions[pair_key] = preds

    print(f"   ✓ 加载了 {len(pair_predictions)} 个 unique pair 的预测")
    return dict(pair_predictions)


def load_gt_data(input_file: str) -> Dict[str, List[Dict]]:
    """加载 GT 数据"""
    print(f"📖 加载 GT 数据: {input_file}")
    data = load_json(input_file)
    gt_relations = {}
    for img_data in data:
        image_id = str(img_data['image_id'])
        gt_relations[image_id] = img_data.get('relations', [])
    print(f"   ✓ 加载了 {len(gt_relations)} 张图片的 GT")
    return gt_relations


def load_gt_objects(input_file: str) -> Dict[str, Dict[int, str]]:
    """加载 GT 物体数据，返回 {image_id: {obj_id: class_name}}"""
    data = load_json(input_file)
    gt_objects = {}
    for img_data in data:
        image_id = str(img_data['image_id'])
        gt_objects[image_id] = {obj['id']: obj['class_name'] for obj in img_data.get('objects', [])}
    return gt_objects


def compute_triplet_scores_topk(
    pair_predictions: Dict,
    obj_predictions: Dict[str, List[Tuple[str, float]]],
    gt_relations: Dict[str, List[Dict]],
    obj_topk: int = 3
) -> Dict[str, List[Dict]]:
    """计算所有三元组分数"""
    gt_lookup = {}
    for img_id, relations in gt_relations.items():
        for rel in relations:
            subj_id = str(rel.get('subject_id', ''))
            obj_id = str(rel.get('object_id', ''))
            predicate = rel.get('predicate', '')
            key = (str(img_id), subj_id, obj_id, predicate)
            gt_lookup[key] = rel

    per_image_triplets = defaultdict(list)
    total_candidates = 0

    for (img_id, subj_id, obj_id), rel_preds in pair_predictions.items():
        subj_key = f"{img_id}_{subj_id}"
        obj_key = f"{img_id}_{obj_id}"
        subj_candidates = obj_predictions.get(subj_key, obj_predictions.get(subj_id, []))
        obj_candidates = obj_predictions.get(obj_key, obj_predictions.get(obj_id, []))

        if not subj_candidates or not obj_candidates:
            continue

        subj_candidates = subj_candidates[:obj_topk]
        obj_candidates = obj_candidates[:obj_topk]

        for subj_cls, subj_score in subj_candidates:
            for obj_cls, obj_score in obj_candidates:
                for rel_pred in rel_preds:
                    predicate = rel_pred['predicate']
                    rel_score = rel_pred['similarity']
                    triple_score = rel_score * subj_score * obj_score
                    gt_key = (img_id, subj_id, obj_id, predicate)
                    is_correct = gt_key in gt_lookup

                    triplet = {
                        'image_id': img_id,
                        'subject_id': subj_id,
                        'object_id': obj_id,
                        'subject_class': subj_cls,
                        'object_class': obj_cls,
                        'predicate': predicate,
                        'subject_score': subj_score,
                        'object_score': obj_score,
                        'rel_score': rel_score,
                        'triple_score': triple_score,
                        'is_correct': is_correct,
                        'has_gt': rel_pred.get('has_gt', False),
                        'gt_predicate': rel_pred.get('gt_predicate'),
                    }
                    per_image_triplets[img_id].append(triplet)
                    total_candidates += 1

    return dict(per_image_triplets)


# ==================== 分析 1：物体检测瓶颈 ====================

def analyze_object_detection_bottleneck(
    gt_relations: Dict[str, List[Dict]],
    gt_objects: Dict[str, Dict[int, str]],
    obj_predictions: Dict[str, List[Tuple[str, float]]],
    obj_topk: int = 3
) -> Dict[str, Any]:
    """分析物体检测对 Recall 的影响"""
    print("\n" + "=" * 80)
    print("分析 1：物体检测瓶颈")
    print("=" * 80)

    stats = {
        'total_gt_triples': 0,
        'subj_top1_correct': 0,
        'subj_top3_correct': 0,
        'obj_top1_correct': 0,
        'obj_top3_correct': 0,
        'both_top1_correct': 0,
        'both_top3_correct': 0,
        'at_least_one_top1_correct': 0,
        'subj_score_when_correct': [],
        'subj_score_when_wrong': [],
        'obj_score_when_correct': [],
        'obj_score_when_wrong': [],
    }

    for img_id, relations in gt_relations.items():
        gt_obj_map = gt_objects.get(img_id, {})
        for rel in relations:
            subj_id = rel.get('subject_id')
            obj_id = rel.get('object_id')
            subj_gt_class = gt_obj_map.get(subj_id)
            obj_gt_class = gt_obj_map.get(obj_id)

            if subj_gt_class is None or obj_gt_class is None:
                continue

            stats['total_gt_triples'] += 1
            subj_key = f"{img_id}_{subj_id}"
            obj_key = f"{img_id}_{obj_id}"
            subj_preds = obj_predictions.get(subj_key, [])
            obj_preds = obj_predictions.get(obj_key, [])

            subj_top_classes = [c for c, _ in subj_preds[:obj_topk]]
            obj_top_classes = [c for c, _ in obj_preds[:obj_topk]]
            subj_top1 = subj_top_classes[0] if subj_top_classes else None
            obj_top1 = obj_top_classes[0] if obj_top_classes else None

            subj_top1_correct = subj_top1 == subj_gt_class
            obj_top1_correct = obj_top1 == obj_gt_class
            subj_top3_correct = subj_gt_class in subj_top_classes
            obj_top3_correct = obj_gt_class in obj_top_classes

            if subj_top1_correct:
                stats['subj_top1_correct'] += 1
                stats['subj_score_when_correct'].append(subj_preds[0][1] if subj_preds else 0)
            else:
                stats['subj_score_when_wrong'].append(subj_preds[0][1] if subj_preds else 0)

            if obj_top1_correct:
                stats['obj_top1_correct'] += 1
                stats['obj_score_when_correct'].append(obj_preds[0][1] if obj_preds else 0)
            else:
                stats['obj_score_when_wrong'].append(obj_preds[0][1] if obj_preds else 0)

            if subj_top3_correct:
                stats['subj_top3_correct'] += 1
            if obj_top3_correct:
                stats['obj_top3_correct'] += 1

            if subj_top1_correct and obj_top1_correct:
                stats['both_top1_correct'] += 1
            if subj_top3_correct and obj_top3_correct:
                stats['both_top3_correct'] += 1
            if subj_top1_correct or obj_top1_correct:
                stats['at_least_one_top1_correct'] += 1

    total = stats['total_gt_triples']
    print(f"\n📊 GT Triple 总数: {total}")
    print(f"\n物体 Top-1 准确率:")
    print(f"   主语: {stats['subj_top1_correct']}/{total} = {stats['subj_top1_correct']/total*100:.2f}%")
    print(f"   宾语: {stats['obj_top1_correct']}/{total} = {stats['obj_top1_correct']/total*100:.2f}%")
    print(f"   主+宾均正确: {stats['both_top1_correct']}/{total} = {stats['both_top1_correct']/total*100:.2f}%")
    print(f"   至少一个正确: {stats['at_least_one_top1_correct']}/{total} = {stats['at_least_one_top1_correct']/total*100:.2f}%")

    print(f"\n物体 Top-{obj_topk} 准确率:")
    print(f"   主语: {stats['subj_top3_correct']}/{total} = {stats['subj_top3_correct']/total*100:.2f}%")
    print(f"   宾语: {stats['obj_top3_correct']}/{total} = {stats['obj_top3_correct']/total*100:.2f}%")
    print(f"   主+宾均正确: {stats['both_top3_correct']}/{total} = {stats['both_top3_correct']/total*100:.2f}%")

    if stats['subj_score_when_correct']:
        print(f"\n预测置信度分析:")
        print(f"   主语正确时平均分数: {np.mean(stats['subj_score_when_correct']):.4f}")
        print(f"   主语错误时平均分数: {np.mean(stats['subj_score_when_wrong']):.4f}")
        print(f"   宾语正确时平均分数: {np.mean(stats['obj_score_when_correct']):.4f}")
        print(f"   宾语错误时平均分数: {np.mean(stats['obj_score_when_wrong']):.4f}")

    return {
        'subj_top1_acc': stats['subj_top1_correct'] / total if total > 0 else 0,
        'obj_top1_acc': stats['obj_top1_correct'] / total if total > 0 else 0,
        'both_top1_acc': stats['both_top1_correct'] / total if total > 0 else 0,
        'both_topk_acc': stats['both_top3_correct'] / total if total > 0 else 0,
        'at_least_one_top1_acc': stats['at_least_one_top1_correct'] / total if total > 0 else 0,
    }


# ==================== 分析 2：GT pair 过滤瓶颈 ====================

def analyze_filtering_bottleneck(
    gt_relations: Dict[str, List[Dict]],
    pair_predictions: Dict[Tuple[str, str, str], List[Dict]],
    distance_filter_file: str = None,
    stage1_file: str = None,
    k: int = 100
) -> Dict[str, Any]:
    """分析过滤流水线对 GT 的损失"""
    print("\n" + "=" * 80)
    print("分析 2：GT pair 过滤瓶颈")
    print("=" * 80)

    # 统计每张图的 GT triple
    gt_triples_per_image = defaultdict(set)
    for img_id, relations in gt_relations.items():
        for rel in relations:
            subj_id = str(rel.get('subject_id', ''))
            obj_id = str(rel.get('object_id', ''))
            predicate = rel.get('predicate', '')
            gt_triples_per_image[img_id].add((subj_id, obj_id, predicate))

    total_gt_triples = sum(len(t) for t in gt_triples_per_image.values())
    print(f"\n📊 原始 GT Triple 总数: {total_gt_triples}")

    # 检查哪些 GT triple 在 pair_predictions 中
    in_pool_gt_triples = 0
    for img_id, gt_set in gt_triples_per_image.items():
        for subj_id, obj_id, predicate in gt_set:
            pair_key = (img_id, subj_id, obj_id)
            if pair_key in pair_predictions:
                # 检查该谓词是否有预测
                preds = pair_predictions[pair_key]
                pred_predicates = [p['predicate'] for p in preds]
                if predicate in pred_predicates:
                    in_pool_gt_triples += 1

    print(f"\n📊 进入候选池的 GT Triple: {in_pool_gt_triples}/{total_gt_triples} = {in_pool_gt_triples/total_gt_triples*100:.2f}%")

    # 计算理论 Recall 上限
    theoretical_recall = 0
    for img_id, gt_set in gt_triples_per_image.items():
        in_pool = 0
        for subj_id, obj_id, predicate in gt_set:
            pair_key = (img_id, subj_id, obj_id)
            if pair_key in pair_predictions:
                preds = pair_predictions[pair_key]
                pred_predicates = [p['predicate'] for p in preds]
                if predicate in pred_predicates:
                    in_pool += 1
        # 理论上限：若 top-k 全为 GT，则 Recall = min(k, in_pool) / len(gt_set)
        img_recall_upper = min(k, in_pool) / len(gt_set) if gt_set else 0
        theoretical_recall += img_recall_upper

    theoretical_recall_avg = theoretical_recall / len(gt_triples_per_image) if gt_triples_per_image else 0
    print(f"\n📊 理论 Recall@{k} 上限（若排序完美）: {theoretical_recall_avg:.4f} ({theoretical_recall_avg*100:.2f}%)")
    print(f"   说明：由于过滤导致 {100 - theoretical_recall_avg*100:.2f}% 的 GT 永远无法被召回")

    # 如果有距离过滤文件，分析过滤效果
    if distance_filter_file and os.path.exists(distance_filter_file):
        print(f"\n📖 分析距离过滤: {distance_filter_file}")
        dist_data = load_json(distance_filter_file)
        dist_results = dist_data.get('filtered_results', {})

        kept_gt_pairs = 0
        for img_id, gt_set in gt_triples_per_image.items():
            img_id_raw = int(img_id) if img_id.isdigit() else img_id
            if str(img_id_raw) in dist_results:
                filtered_pairs = dist_results[str(img_id_raw)].get('filtered_pairs', [])
                pair_set = set((p[0], p[1]) for p in filtered_pairs)
            elif img_id_raw in dist_results:
                filtered_pairs = dist_results[img_id_raw].get('filtered_pairs', [])
                pair_set = set((p[0], p[1]) for p in filtered_pairs)
            else:
                pair_set = set()
            for subj_id, obj_id, _ in gt_set:
                if (int(subj_id), int(obj_id)) in pair_set or (subj_id, obj_id) in pair_set:
                    kept_gt_pairs += 1

        print(f"   距离过滤后保留的 GT pair: {kept_gt_pairs}/{total_gt_triples}")

    return {
        'total_gt_triples': total_gt_triples,
        'in_pool_gt_triples': in_pool_gt_triples,
        'pool_coverage': in_pool_gt_triples / total_gt_triples if total_gt_triples > 0 else 0,
        'theoretical_recall_upper': theoretical_recall_avg,
        'recall_loss_due_to_filtering': 1 - theoretical_recall_avg,
    }


# ==================== 分析 3：非 GT 占比与排序压制 ====================

def analyze_ranking_suppression(
    per_image_triplets: Dict[str, List[Dict]],
    gt_relations: Dict[str, List[Dict]],
    k: int = 100
) -> Dict[str, Any]:
    """分析 GT triple 在排序中的位置"""
    print("\n" + "=" * 80)
    print("分析 3：非 GT 占比与排序压制")
    print("=" * 80)

    total_triplets = 0
    gt_triplets = 0
    gt_ranks = []
    gt_scores = []
    non_gt_scores = []
    topk_gt_counts = []

    for img_id, triplets in per_image_triplets.items():
        # 按 triple_score 降序排序
        sorted_triplets = sorted(triplets, key=lambda x: x['triple_score'], reverse=True)

        # 统计 GT triple 的排名
        seen_gt = set()
        for rank, triplet in enumerate(sorted_triplets, 1):
            total_triplets += 1
            if triplet['is_correct']:
                gt_triplets += 1
                gt_key = (triplet['subject_id'], triplet['object_id'], triplet['predicate'])
                if gt_key not in seen_gt:
                    seen_gt.add(gt_key)
                    gt_ranks.append(rank)
                    gt_scores.append(triplet['triple_score'])
            else:
                non_gt_scores.append(triplet['triple_score'])

        # 统计 top-k 中 GT 数量
        top_k = sorted_triplets[:k]
        gt_in_topk = sum(1 for t in top_k if t['is_correct'])
        topk_gt_counts.append(gt_in_topk)

    print(f"\n📊 Triple 总数: {total_triplets}")
    print(f"📊 GT Triple 数: {gt_triplets} ({gt_triplets/total_triplets*100:.2f}%)")

    if gt_ranks:
        print(f"\n📊 GT Triple 排名分布:")
        print(f"   中位数排名: {np.median(gt_ranks):.0f}")
        print(f"   P75 排名: {np.percentile(gt_ranks, 75):.0f}")
        print(f"   P90 排名: {np.percentile(gt_ranks, 90):.0f}")
        print(f"   最小排名: {min(gt_ranks)}")
        print(f"   最大排名: {max(gt_ranks)}")

    print(f"\n📊 Top-{k} 中 GT 数量分布:")
    print(f"   平均每图: {np.mean(topk_gt_counts):.2f}")
    print(f"   中位数: {np.median(topk_gt_counts):.0f}")
    print(f"   最大值: {max(topk_gt_counts) if topk_gt_counts else 0}")

    if gt_scores and non_gt_scores:
        print(f"\n📊 Triple Score 分布:")
        print(f"   GT triple 平均分数: {np.mean(gt_scores):.6f}")
        print(f"   GT triple 中位数分数: {np.median(gt_scores):.6f}")
        print(f"   非 GT triple 平均分数: {np.mean(non_gt_scores):.6f}")
        print(f"   非 GT triple 中位数分数: {np.median(non_gt_scores):.6f}")

        score_gap = np.median(non_gt_scores) - np.median(gt_scores)
        if score_gap > 0:
            print(f"\n⚠️  警告：非 GT triple 的中位数分数高于 GT triple ({score_gap:.6f})")
            print(f"   这说明 GT triple 在排序中被非 GT triple 压制！")

    return {
        'total_triplets': total_triplets,
        'gt_triplets': gt_triplets,
        'gt_ratio': gt_triplets / total_triplets if total_triplets > 0 else 0,
        'gt_median_rank': np.median(gt_ranks) if gt_ranks else None,
        'gt_p75_rank': np.percentile(gt_ranks, 75) if gt_ranks else None,
        'gt_p90_rank': np.percentile(gt_ranks, 90) if gt_ranks else None,
        'avg_gt_in_topk': np.mean(topk_gt_counts) if topk_gt_counts else 0,
        'gt_median_score': np.median(gt_scores) if gt_scores else None,
        'non_gt_median_score': np.median(non_gt_scores) if non_gt_scores else None,
        'score_gap': np.median(non_gt_scores) - np.median(gt_scores) if gt_scores and non_gt_scores else 0,
    }


# ==================== 综合诊断与建议 ====================

def generate_diagnosis_report(
    obj_bottleneck: Dict,
    filter_bottleneck: Dict,
    ranking_bottleneck: Dict,
    k: int
) -> Dict[str, Any]:
    """生成综合诊断报告"""
    print("\n" + "=" * 80)
    print("综合诊断结论")
    print("=" * 80)

    issues = []
    recommendations = []

    # 分析 1：物体检测
    both_top1_acc = obj_bottleneck.get('both_top1_acc', 0)
    if both_top1_acc < 0.5:
        issues.append(f"物体检测严重不佳：只有 {both_top1_acc*100:.1f}% 的 GT triple 主宾均正确")
        recommendations.append("1. 优先改进 Stage0 物体分类模型，或增加物体分类的 Top-K（当前 3 -> 5）")
    elif both_top1_acc < 0.7:
        issues.append(f"物体检测中等不佳：{both_top1_acc*100:.1f}% 的 GT triple 主宾均正确")
        recommendations.append("1. 考虑微调 Stage0 模型或放宽 Top-K 到 5")
    else:
        print(f"✅ 物体检测表现良好：{both_top1_acc*100:.1f}% 主宾均正确")

    # 分析 2：过滤
    pool_coverage = filter_bottleneck.get('pool_coverage', 0)
    recall_loss = filter_bottleneck.get('recall_loss_due_to_filtering', 0)
    if recall_loss > 0.3:
        issues.append(f"过滤过于激进：理论 Recall 上限仅 {100-recall_loss*100:.1f}%，损失了 {recall_loss*100:.1f}% GT")
        recommendations.append("2. 放宽过滤阈值：")
        recommendations.append("   - 距离过滤：放宽阈值或禁用")
        recommendations.append("   - Stage1：增加 per-image top-K pair 数量")
        recommendations.append("   - 考虑在 Stage2 使用 --all_pairs 保留更多 pair")
    elif recall_loss > 0.15:
        issues.append(f"过滤中等激进：损失了约 {recall_loss*100:.1f}% 的 GT")
        recommendations.append("2. 适度放宽过滤，增加候选池大小")
    else:
        print(f"✅ 过滤合理：理论 Recall 上限 {100-recall_loss*100:.1f}%")

    # 分析 3：排序
    score_gap = ranking_bottleneck.get('score_gap', 0)
    gt_median_rank = ranking_bottleneck.get('gt_median_rank', 999999)
    if score_gap > 0:
        issues.append(f"排序压制严重：非 GT triple 分数系统性高于 GT")
        recommendations.append("3. 检查 triple_score 计算逻辑：")
        recommendations.append("   - 确认 obj_score 使用 GT 类别还是预测类别")
        recommendations.append("   - 考虑调整 triple_score = rel_score × obj_score 的权重")
        recommendations.append("   - 加强关系预测模型（Stage1）的准确性")
    elif gt_median_rank > k:
        issues.append(f"GT triple 排名偏低：中位数排名 {gt_median_rank:.0f} > {k}")
        recommendations.append("3. 即使放宽 top-K，也需要改进关系预测质量")
    else:
        print(f"✅ 排序表现良好：GT median rank = {gt_median_rank:.0f}")

    # 主导因素判断
    print(f"\n🔍 识别到 {len(issues)} 个主要瓶颈:")
    for i, issue in enumerate(issues, 1):
        print(f"   {i}. {issue}")

    print(f"\n💡 改进建议:")
    for rec in recommendations:
        print(f"   {rec}")

    # 优先级判断
    if both_top1_acc < 0.5:
        dominant = "物体检测"
    elif recall_loss > 0.3:
        dominant = "过滤过强"
    elif score_gap > 0:
        dominant = "排序压制"
    else:
        dominant = "多因素综合"

    print(f"\n🎯 主导瓶颈: {dominant}")
    print(f"   建议优先解决：{recommendations[0] if recommendations else '无'}")

    return {
        'issues': issues,
        'recommendations': recommendations,
        'dominant_bottleneck': dominant,
    }


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(
        description='SGCLS Recall@100 效果瓶颈诊断'
    )
    parser.add_argument(
        '--gt_file',
        type=str,
        default=DEFAULT_INPUT_FILE,
        help=f'GT 数据文件 (默认: {DEFAULT_INPUT_FILE})'
    )
    parser.add_argument(
        '--obj_file',
        type=str,
        default=DEFAULT_OBJ_FILE,
        help=f'物体分类结果文件 (默认: {DEFAULT_OBJ_FILE})'
    )
    parser.add_argument(
        '--rel_file',
        type=str,
        default=DEFAULT_REL_FILE,
        help=f'关系预测结果文件 (默认: {DEFAULT_REL_FILE})'
    )
    parser.add_argument(
        '--distance_filter_file',
        type=str,
        default=DEFAULT_DISTANCE_FILTER_FILE,
        help=f'距离过滤结果文件 (默认: {DEFAULT_DISTANCE_FILTER_FILE})'
    )
    parser.add_argument(
        '--stage1_file',
        type=str,
        default=DEFAULT_STAGE1_FILE,
        help=f'Stage1 结果文件 (默认: {DEFAULT_STAGE1_FILE})'
    )
    parser.add_argument(
        '--k',
        type=int,
        default=100,
        help='Recall@K 的 K 值 (默认: 100)'
    )
    parser.add_argument(
        '--obj_topk',
        type=int,
        default=5,
        help='物体 Top-K (默认: 3)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='输出 JSON 报告路径 (可选)'
    )

    args = parser.parse_args()

    print("=" * 80)
    print("SGCLS Recall@100 效果瓶颈诊断")
    print("=" * 80)
    print(f"\n配置:")
    print(f"  GT 文件: {args.gt_file}")
    print(f"  物体分类: {args.obj_file}")
    print(f"  关系预测: {args.rel_file}")
    print(f"  Recall@K: {args.k}")
    print(f"  物体 Top-K: {args.obj_topk}")
    print("=" * 80)

    # 加载数据
    print("\n📖 加载数据...")
    gt_relations = load_gt_data(args.gt_file)
    gt_objects = load_gt_objects(args.gt_file)
    obj_predictions = load_object_predictions(args.obj_file, topk=args.obj_topk)
    pair_predictions = load_relation_predictions(args.rel_file)

    # 分析 1：物体检测瓶颈
    obj_bottleneck = analyze_object_detection_bottleneck(
        gt_relations, gt_objects, obj_predictions, args.obj_topk
    )

    # 分析 2：GT pair 过滤瓶颈
    filter_bottleneck = analyze_filtering_bottleneck(
        gt_relations, pair_predictions,
        args.distance_filter_file, args.stage1_file, args.k
    )

    # 分析 3：非 GT 占比与排序压制
    per_image_triplets = compute_triplet_scores_topk(
        pair_predictions, obj_predictions, gt_relations, args.obj_topk
    )
    ranking_bottleneck = analyze_ranking_suppression(per_image_triplets, gt_relations, args.k)

    # 综合诊断
    diagnosis = generate_diagnosis_report(obj_bottleneck, filter_bottleneck, ranking_bottleneck, args.k)

    # 保存报告
    if args.output:
        report = {
            'config': {
                'gt_file': args.gt_file,
                'obj_file': args.obj_file,
                'rel_file': args.rel_file,
                'k': args.k,
                'obj_topk': args.obj_topk,
            },
            'object_detection': obj_bottleneck,
            'filtering': filter_bottleneck,
            'ranking': ranking_bottleneck,
            'diagnosis': diagnosis,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.output)) or '.', exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n💾 报告已保存: {args.output}")

    print("\n" + "=" * 80)
    print("诊断完成")
    print("=" * 80)


if __name__ == '__main__':
    main()
