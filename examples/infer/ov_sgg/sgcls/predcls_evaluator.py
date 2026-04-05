"""
PredCls 风格场景图评估器

此脚本实现 PredCls 设置下的场景图评估：
1. 物体直接使用 Ground Truth（从 input_file 的 objects 获取）
2. 加载关系预测结果（50 个谓词分数）
3. 仅对谓词参与排序计算：triple_score = rel_score（不使用物体分数）
4. 计算 Recall@K / Mean Recall@K

与 SGCLS 评估器的核心差异：
- 物体类别来源：GT 而非预测
- 排序分数：仅谓词相似度（无物体分数乘法）
- 每 pair 候选数：50（而非 Top-K × Top-K × 50）
"""

import json
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Any
import os

# Base 和 Novel 类谓词分类映射（与 sgcls_evaluator.py 一致）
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
# 数据目录
DATASET_DIR = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150"
OUTPUT_BASE_DIR = "/public/home/xiaojw2025/Data/sgcls_results"

# 默认输入文件
DEFAULT_INPUT_FILE = f"{DATASET_DIR}/test_5000_v2.json"
DEFAULT_REL_FILE = f"{OUTPUT_BASE_DIR}/qwen3vl_4b_5000_alltop1_v2.json"
# 默认输出文件
DEFAULT_OUTPUT_FILE = f"{OUTPUT_BASE_DIR}/predcls_evaluation_results.json"

# 默认共现矩阵文件（从VG150训练集预计算）
DEFAULT_CO_OCCURRENCE_FILE = f"{DATASET_DIR}/co_occurrence_matrix.json"


# ==================== 共现矩阵加载（用于过滤不合理三元组） ====================

def load_co_occurrence_matrix(co_occurrence_file: str) -> Dict[str, int]:
    """
    加载训练集共现矩阵
    
    Returns:
        {(subj, pred, obj): count} 或 {"subj|pred|obj": count}
    """
    if not os.path.exists(co_occurrence_file):
        return None
    
    print(f"📖 加载共现矩阵: {co_occurrence_file}")
    with open(co_occurrence_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    co_occurrence = data.get('co_occurrence', {})
    print(f"   ✓ 加载了 {len(co_occurrence)} 个三元组共现记录")
    return co_occurrence


def is_plausible_triplet(
    subj_class: str,
    predicate: str,
    obj_class: str,
    co_occurrence: Dict[str, int],
    threshold: int = 1
) -> bool:
    """
    检查三元组是否在训练集中出现过（或出现次数 >= threshold）
    
    Args:
        subj_class: 主语类别
        predicate: 谓词
        obj_class: 宾语类别
        co_occurrence: 共现矩阵
        threshold: 最小出现次数阈值
    
    Returns:
        若共现次数 >= threshold 则返回True
    """
    if co_occurrence is None:
        return True  # 无共现矩阵时不过滤
    
    # 尝试两种格式
    key_tuple = (subj_class, predicate, obj_class)
    key_str = f"{subj_class}|{predicate}|{obj_class}"
    
    count = co_occurrence.get(key_str, 0)
    if count == 0 and key_tuple in co_occurrence:
        count = co_occurrence[key_tuple]
    
    return count >= threshold


# ==================== 数据加载模块 ====================

def load_json(path: str) -> Dict:
    """加载 JSON 文件"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_relation_predictions(rel_result_file: str) -> Dict[Tuple[str, str, str], List[Dict]]:
    """
    从关系预测结果加载每个 pair 的 50 个谓词分数
    
    Returns:
        {(image_id, subj_id, obj_id): [pred1, pred2, ...]}  # 50 个谓词预测
    """
    print(f"📖 加载关系预测结果: {rel_result_file}")
    rel_data = load_json(rel_result_file)
    
    pair_predictions = defaultdict(list)
    
    # 支持两种格式的输入：
    # 1. Stage1 SGCLS 输出: per_image_candidates
    # 2. Stage3 输出: per_image_all_candidates
    
    if 'per_image_all_candidates' in rel_data:
        candidates_dict = rel_data['per_image_all_candidates']
    elif 'per_image_candidates' in rel_data:
        candidates_dict = rel_data['per_image_candidates']
    else:
        raise ValueError(f"无法识别的关系预测结果格式: {rel_result_file}")
    
    for image_id, candidates in candidates_dict.items():
        # 按 pair 分组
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
                'subject': cand.get('subject'),  # GT 类别名（如果存在）
                'object': cand.get('object'),    # GT 类别名（如果存在）
            })
        
        # 保存每个 pair 的预测
        for pair_key, preds in pair_candidates.items():
            pair_predictions[pair_key] = preds
    
    print(f"   ✓ 加载了 {len(pair_predictions)} 个 unique pair 的预测")
    return dict(pair_predictions)


def load_gt_data(input_file: str) -> Tuple[Dict[str, List[Dict]], Dict[Tuple[str, str], str]]:
    """
    加载 GT 数据和物体类别映射
    
    Returns:
        gt_relations: {image_id: [relations]}
        obj_class_map: {(image_id, obj_id): class_name}
    """
    print(f"📖 加载 GT 数据: {input_file}")
    data = load_json(input_file)
    
    gt_relations = {}
    obj_class_map = {}
    
    for img_data in data:
        image_id = str(img_data['image_id'])
        gt_relations[image_id] = img_data.get('relations', [])
        
        # 建立物体类别映射 (image_id, obj_id) -> class_name
        for obj in img_data.get('objects', []):
            obj_id = str(obj.get('id', ''))
            class_name = obj.get('class_name', '')
            if obj_id and class_name:
                obj_class_map[(image_id, obj_id)] = class_name
    
    print(f"   ✓ 加载了 {len(gt_relations)} 张图片的 GT")
    print(f"   ✓ 建立了 {len(obj_class_map)} 个物体的类别映射")
    return gt_relations, obj_class_map


# ==================== PredCls 核心计算 ====================

def compute_triplet_scores_predcls(
    pair_predictions: Dict,
    obj_class_map: Dict[Tuple[str, str], str],
    gt_relations: Dict[str, List[Dict]],
    co_occurrence: Dict[str, int] = None,
    co_occurrence_threshold: int = 1,
    predicate_top_ratio: float = 1.0
) -> Dict[str, List[Dict]]:
    """
    计算 PredCls 风格的三元组分数
    
    核心差异：
    - 物体类别来自 GT (obj_class_map)，不使用预测
    - 排序分数仅用 rel_score（无物体分数乘法）
    - 每 pair 最多 50 个候选（而非 Top-K × Top-K × 50）
    
    Args:
        pair_predictions: {(img_id, subj_id, obj_id): [preds]}
        obj_class_map: {(image_id, obj_id): class_name} - GT 物体类别映射
        gt_relations: {img_id: [relations]}
        co_occurrence: 训练集共现矩阵，用于过滤
        co_occurrence_threshold: 共现频率阈值
        predicate_top_ratio: 每 pair 保留的谓词比例
    
    Returns:
        {image_id: [triplet1, triplet2, ...]}
    """
    print(f"\n🔧 计算 PredCls 三元组分数")
    print(f"   策略: GT 物体 × 谓词排序（无物体分数）")
    if co_occurrence:
        print(f"   共现过滤: 启用 (threshold={co_occurrence_threshold})")
    if predicate_top_ratio < 1.0:
        print(f"   谓词过滤: 启用 (ratio={predicate_top_ratio}, 保留 top-{int(50 * predicate_top_ratio)}/50)")
    
    # 先建立 GT 关系查找表
    gt_lookup = {}  # {(img_id, subj_id, obj_id, pred_class): gt_info}
    for img_id, relations in gt_relations.items():
        for rel in relations:
            subj_id = str(rel.get('subject_id', ''))
            obj_id = str(rel.get('object_id', ''))
            predicate = rel.get('predicate', '')
            key = (str(img_id), subj_id, obj_id, predicate)
            gt_lookup[key] = rel
    
    per_image_triplets = defaultdict(list)
    total_candidates = 0
    missing_class_count = 0
    
    for (img_id, subj_id, obj_id), rel_preds in pair_predictions.items():
        # 从 GT 获取物体类别
        subj_class = obj_class_map.get((img_id, subj_id))
        obj_class = obj_class_map.get((img_id, obj_id))
        
        # 如果 GT 映射中没有，尝试从 candidate 的 subject/object 字段获取
        if not subj_class and rel_preds:
            subj_class = rel_preds[0].get('subject', '')
        if not obj_class and rel_preds:
            obj_class = rel_preds[0].get('object', '')
        
        if not subj_class or not obj_class:
            missing_class_count += 1
            continue
        
        # 谓词过滤：只保留 top-ratio 的高置信度谓词
        if predicate_top_ratio < 1.0 and rel_preds:
            rel_preds_sorted = sorted(rel_preds, key=lambda x: x.get('similarity', 0), reverse=True)
            keep_n = max(1, int(len(rel_preds_sorted) * predicate_top_ratio))
            rel_preds = rel_preds_sorted[:keep_n]
        
        # 遍历该 pair 的所有谓词预测
        for rel_pred in rel_preds:
            predicate = rel_pred['predicate']
            rel_score = rel_pred['similarity']
            
            # 共现过滤
            if co_occurrence is not None:
                if not is_plausible_triplet(subj_class, predicate, obj_class, 
                                             co_occurrence, co_occurrence_threshold):
                    continue
            
            # PredCls：仅用谓词分数排序（不乘以物体分数）
            triple_score = rel_score
            
            # 检查是否匹配 GT
            gt_key = (img_id, subj_id, obj_id, predicate)
            is_correct = gt_key in gt_lookup
            
            triplet = {
                'image_id': img_id,
                'subject_id': subj_id,
                'object_id': obj_id,
                'subject_class': subj_class,  # GT 类别
                'object_class': obj_class,    # GT 类别
                'predicate': predicate,
                'rel_score': rel_score,
                'triple_score': triple_score,
                'is_correct': is_correct,
                'has_gt': rel_pred.get('has_gt', False),
                'gt_predicate': rel_pred.get('gt_predicate'),
            }
            
            per_image_triplets[img_id].append(triplet)
            total_candidates += 1
    
    if missing_class_count > 0:
        print(f"   ⚠️  {missing_class_count} 个 pair 因缺少物体类别被跳过")
    
    avg_per_image = total_candidates / len(per_image_triplets) if per_image_triplets else 0
    avg_per_pair = total_candidates / len(pair_predictions) if pair_predictions else 0
    
    print(f"   ✓ 生成 {total_candidates} 个三元组候选")
    print(f"   ✓ 平均每图: {avg_per_image:.0f} 个")
    print(f"   ✓ 平均每 pair: {avg_per_pair:.0f} 个")
    print(f"   ✓ PredCls 优势:")
    print(f"      SGCLS 候选数: Top-K × Top-K × 50 = 多变")
    print(f"      PredCls 候选数: 50 / pair（固定）")
    
    return dict(per_image_triplets)


# ==================== 评估指标计算 ====================

def compute_recall_at_k(
    per_image_triplets: Dict[str, List[Dict]],
    gt_relations: Dict[str, List[Dict]],
    k: int = 100,
    strict_mode: bool = True
) -> Dict[str, Any]:
    """
    计算 Recall@K，并分别统计 all / base / novel 谓词类别
    
    Args:
        per_image_triplets: {img_id: [triplets]}
        gt_relations: {img_id: [gt_rels]}
        k: Top-K
        strict_mode: 是否使用严格匹配模式
    
    Returns:
        评估结果字典（含 all/base/novel 分类统计）
    """
    print(f"\n📊 计算 Recall@{k}")
    
    per_image_results = []
    total_recalled = 0
    total_gt = 0
    total_recalled_base = 0
    total_gt_base = 0
    total_recalled_novel = 0
    total_gt_novel = 0
    image_recalls_base = []
    image_recalls_novel = []
    
    for img_id, triplets in per_image_triplets.items():
        # 获取该图的 GT 关系
        gt_rels = gt_relations.get(img_id, [])
        
        # 建立 GT 集合 (subject_id, object_id, predicate)
        gt_set = set()
        gt_set_base = set()
        gt_set_novel = set()
        for rel in gt_rels:
            subj_id = str(rel.get('subject_id', ''))
            obj_id = str(rel.get('object_id', ''))
            predicate = rel.get('predicate', '')
            key = (subj_id, obj_id, predicate)
            gt_set.add(key)
            cat = PREDICATE_CATEGORY_MAPPING.get(predicate, 'base')
            if cat == 'base':
                gt_set_base.add(key)
            else:
                gt_set_novel.add(key)
        
        # 按 triple_score 降序排序
        sorted_triplets = sorted(triplets, key=lambda x: x['triple_score'], reverse=True)
        
        # 取 Top-K
        top_k = sorted_triplets[:k]
        
        # 统计命中的 GT（去重）
        recalled_gt = set()
        recalled_gt_base = set()
        recalled_gt_novel = set()
        for triplet in top_k:
            if triplet['is_correct']:
                subj_id = triplet['subject_id']
                obj_id = triplet['object_id']
                predicate = triplet['predicate']
                gt_key = (subj_id, obj_id, predicate)
                recalled_gt.add(gt_key)
                cat = PREDICATE_CATEGORY_MAPPING.get(predicate, 'base')
                if cat == 'base':
                    recalled_gt_base.add(gt_key)
                else:
                    recalled_gt_novel.add(gt_key)
        
        recall = len(recalled_gt) / len(gt_set) if gt_set else 0.0
        recall_base = len(recalled_gt_base) / len(gt_set_base) if gt_set_base else 0.0
        recall_novel = len(recalled_gt_novel) / len(gt_set_novel) if gt_set_novel else 0.0
        
        per_image_results.append({
            'image_id': img_id,
            'recall@k': recall,
            'k': k,
            'actual_k': len(top_k),
            'recalled_relations': len(recalled_gt),
            'total_gt_relations': len(gt_set),
        })
        
        total_recalled += len(recalled_gt)
        total_gt += len(gt_set)
        total_recalled_base += len(recalled_gt_base)
        total_gt_base += len(gt_set_base)
        total_recalled_novel += len(recalled_gt_novel)
        total_gt_novel += len(gt_set_novel)
        if gt_set_base:
            image_recalls_base.append(recall_base)
        if gt_set_novel:
            image_recalls_novel.append(recall_novel)
    
    # 计算平均 Recall
    avg_recall = sum(r['recall@k'] for r in per_image_results) / len(per_image_results) if per_image_results else 0.0
    overall_recall = total_recalled / total_gt if total_gt else 0.0
    avg_recall_base = sum(image_recalls_base) / len(image_recalls_base) if image_recalls_base else 0.0
    overall_recall_base = total_recalled_base / total_gt_base if total_gt_base else 0.0
    avg_recall_novel = sum(image_recalls_novel) / len(image_recalls_novel) if image_recalls_novel else 0.0
    overall_recall_novel = total_recalled_novel / total_gt_novel if total_gt_novel else 0.0
    
    print(f"   ✓ [All]   平均 Recall@{k}: {avg_recall:.4f}, 总体: {overall_recall:.4f}, 召回 {total_recalled}/{total_gt}")
    print(f"   ✓ [Base]  平均 Recall@{k}: {avg_recall_base:.4f}, 总体: {overall_recall_base:.4f}, 召回 {total_recalled_base}/{total_gt_base}")
    print(f"   ✓ [Novel] 平均 Recall@{k}: {avg_recall_novel:.4f}, 总体: {overall_recall_novel:.4f}, 召回 {total_recalled_novel}/{total_gt_novel}")
    
    return {
        'avg_recall@k': avg_recall,
        'overall_recall@k': overall_recall,
        'avg_recall@k_base': avg_recall_base,
        'overall_recall@k_base': overall_recall_base,
        'avg_recall@k_novel': avg_recall_novel,
        'overall_recall@k_novel': overall_recall_novel,
        'k': k,
        'total_images': len(per_image_results),
        'total_recalled_relations': total_recalled,
        'total_gt_relations': total_gt,
        'total_recalled_base': total_recalled_base,
        'total_gt_base': total_gt_base,
        'total_recalled_novel': total_recalled_novel,
        'total_gt_novel': total_gt_novel,
        'per_image_results': per_image_results,
    }


def compute_mean_recall_at_k(
    per_image_triplets: Dict[str, List[Dict]],
    gt_relations: Dict[str, List[Dict]],
    k: int = 100
) -> Dict[str, Any]:
    """
    计算 Mean Recall@K
    """
    print(f"\n📊 计算 Mean Recall@{k}")

    # 构建每张图 GT 谓词集合
    gt_predicates_by_image = {}
    all_predicates = set()
    for img_id, gt_rels in gt_relations.items():
        pred_map = defaultdict(set)
        for rel in gt_rels:
            predicate = rel.get('predicate', '')
            subj_id = str(rel.get('subject_id', ''))
            obj_id = str(rel.get('object_id', ''))
            if not predicate:
                continue
            key = (subj_id, obj_id, predicate)
            pred_map[predicate].add(key)
            all_predicates.add(predicate)
        gt_predicates_by_image[img_id] = pred_map

    # 每个谓词收集"每图recall"
    predicate_recall_collect = {p: [] for p in sorted(all_predicates)}
    predicate_hit_total = {p: {'hit': 0, 'total': 0} for p in sorted(all_predicates)}

    for img_id, triplets in per_image_triplets.items():
        gt_pred_map = gt_predicates_by_image.get(img_id, defaultdict(set))
        if not gt_pred_map:
            continue

        sorted_triplets = sorted(triplets, key=lambda x: x['triple_score'], reverse=True)
        top_k = sorted_triplets[:k]

        recalled_by_pred = defaultdict(set)
        for triplet in top_k:
            if not triplet.get('is_correct', False):
                continue
            predicate = triplet.get('predicate', '')
            subj_id = str(triplet.get('subject_id', ''))
            obj_id = str(triplet.get('object_id', ''))
            if not predicate:
                continue
            key = (subj_id, obj_id, predicate)
            if key in gt_pred_map.get(predicate, set()):
                recalled_by_pred[predicate].add(key)

        for predicate, gt_set in gt_pred_map.items():
            gt_cnt = len(gt_set)
            if gt_cnt <= 0:
                continue
            hit_cnt = len(recalled_by_pred.get(predicate, set()))
            predicate_recall_collect[predicate].append(hit_cnt / gt_cnt)
            predicate_hit_total[predicate]['hit'] += hit_cnt
            predicate_hit_total[predicate]['total'] += gt_cnt

    per_predicate_recall = {}
    valid_recalls = []
    valid_recalls_base = []
    valid_recalls_novel = []
    for predicate in sorted(all_predicates):
        recalls = predicate_recall_collect.get(predicate, [])
        if not recalls:
            continue
        avg_recall = sum(recalls) / len(recalls)
        stats = predicate_hit_total[predicate]
        category = PREDICATE_CATEGORY_MAPPING.get(predicate, 'base')
        per_predicate_recall[predicate] = {
            'recall': avg_recall,
            'hit': stats['hit'],
            'total': stats['total'],
            'category': category,
        }
        valid_recalls.append(avg_recall)
        if category == 'base':
            valid_recalls_base.append(avg_recall)
        else:
            valid_recalls_novel.append(avg_recall)

    mean_recall = sum(valid_recalls) / len(valid_recalls) if valid_recalls else 0.0
    mean_recall_base = sum(valid_recalls_base) / len(valid_recalls_base) if valid_recalls_base else 0.0
    mean_recall_novel = sum(valid_recalls_novel) / len(valid_recalls_novel) if valid_recalls_novel else 0.0

    print(f"   ✓ [All]   Mean Recall@{k}: {mean_recall:.4f} ({mean_recall*100:.2f}%), 有效谓词: {len(valid_recalls)}/{len(all_predicates)}")
    print(f"   ✓ [Base]  Mean Recall@{k}: {mean_recall_base:.4f} ({mean_recall_base*100:.2f}%), 有效谓词: {len(valid_recalls_base)}")
    print(f"   ✓ [Novel] Mean Recall@{k}: {mean_recall_novel:.4f} ({mean_recall_novel*100:.2f}%), 有效谓词: {len(valid_recalls_novel)}")

    sorted_preds = sorted(per_predicate_recall.items(), key=lambda x: x[1]['recall'], reverse=True)
    print(f"\n   Top-5 表现最好的谓词:")
    for i, (pred, stats) in enumerate(sorted_preds[:5], 1):
        cat = stats.get('category', 'base')
        print(f"      {i}. {pred:20s} [{cat:5s}]: R={stats['recall']:.4f} ({stats['hit']}/{stats['total']})")

    if len(sorted_preds) > 5:
        print(f"\n   Bottom-5 表现最差的谓词:")
        for i, (pred, stats) in enumerate(sorted_preds[-5:], 1):
            cat = stats.get('category', 'base')
            print(f"      {i}. {pred:20s} [{cat:5s}]: R={stats['recall']:.4f} ({stats['hit']}/{stats['total']})")

    return {
        'mean_recall@k': mean_recall,
        'mean_recall@k_base': mean_recall_base,
        'mean_recall@k_novel': mean_recall_novel,
        'k': k,
        'num_valid_predicates': len(valid_recalls),
        'num_valid_predicates_base': len(valid_recalls_base),
        'num_valid_predicates_novel': len(valid_recalls_novel),
        'total_predicates': len(all_predicates),
        'per_predicate_recall': per_predicate_recall,
    }


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(
        description='PredCls 风格场景图评估器 - 物体使用 GT，仅谓词参与排序'
    )
    parser.add_argument(
        '--rel_file',
        type=str,
        default=DEFAULT_REL_FILE,
        help=f'Relation prediction result file path (default: {DEFAULT_REL_FILE})'
    )
    parser.add_argument(
        '--input_file',
        type=str,
        default=DEFAULT_INPUT_FILE,
        help=f'Input file path with objects and relations (default: {DEFAULT_INPUT_FILE})'
    )
    parser.add_argument(
        '--output_file',
        type=str,
        default=DEFAULT_OUTPUT_FILE,
        help=f'Output result file path (default: {DEFAULT_OUTPUT_FILE})'
    )
    parser.add_argument(
        '--k_values',
        type=int,
        nargs='+',
        default=[50, 100],
        help='K values for Recall/mR calculation (default: 50 100)'
    )
    parser.add_argument(
        '--topk',
        type=int,
        default=None,
        help='Legacy param: compute single K (overrides --k_values)'
    )
    parser.add_argument(
        '--co_occurrence_file',
        type=str,
        default=DEFAULT_CO_OCCURRENCE_FILE,
        help=f'Co-occurrence matrix file for filtering (default: {DEFAULT_CO_OCCURRENCE_FILE})'
    )
    parser.add_argument(
        '--co_occurrence_threshold',
        type=int,
        default=0,
        help='Co-occurrence threshold (default: 1, set to 0 to disable)'
    )
    parser.add_argument(
        '--predicate_top_ratio',
        type=float,
        default=0.02,
        help='Predicate top ratio to keep per pair (default: 1.0 keep all, 0.5 keep top-half)'
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("PredCls 风格场景图评估器")
    print("=" * 80)
    print(f"\n配置:")
    print(f"  关系预测结果: {args.rel_file}")
    print(f"  原始输入文件: {args.input_file}")
    if args.co_occurrence_threshold > 0:
        print(f"  共现过滤: 启用 (文件={args.co_occurrence_file}, threshold={args.co_occurrence_threshold})")
    else:
        print(f"  共现过滤: 禁用")
    if args.predicate_top_ratio < 1.0:
        print(f"  谓词过滤: 启用 (ratio={args.predicate_top_ratio}, 每 pair 保留 top-{int(args.predicate_top_ratio*100)}%)")
    else:
        print(f"  谓词过滤: 禁用 (保留全部谓词)")
    effective_k_values = args.k_values
    if args.topk is not None:
        effective_k_values = [args.topk]
    effective_k_values = sorted({int(k) for k in effective_k_values if int(k) > 0})
    if not effective_k_values:
        raise ValueError("k_values 不能为空且必须为正整数")
    print(f"  Recall/mR@K: {effective_k_values}")
    print(f"  输出文件: {args.output_file}")
    print("=" * 80)
    
    # 1. 加载数据
    print("\n" + "=" * 80)
    print("1. 加载数据")
    print("=" * 80)
    
    pair_predictions = load_relation_predictions(args.rel_file)
    gt_relations, obj_class_map = load_gt_data(args.input_file)
    
    # 加载共现矩阵（如果启用过滤）
    co_occurrence = None
    if args.co_occurrence_threshold > 0:
        co_occurrence = load_co_occurrence_matrix(args.co_occurrence_file)
    
    # 2. 计算三元组分数（PredCls 风格）
    print("\n" + "=" * 80)
    print("2. 计算三元组分数（PredCls）")
    print("=" * 80)
    
    per_image_triplets = compute_triplet_scores_predcls(
        pair_predictions,
        obj_class_map,
        gt_relations,
        co_occurrence=co_occurrence,
        co_occurrence_threshold=args.co_occurrence_threshold,
        predicate_top_ratio=args.predicate_top_ratio
    )
    
    # 3. 计算 Recall@K
    print("\n" + "=" * 80)
    print("3. 计算评估指标")
    print("=" * 80)
    
    recall_results_all = {}
    mean_recall_results_all = {}
    for k in effective_k_values:
        recall_results_all[f"recall@{k}"] = compute_recall_at_k(
            per_image_triplets,
            gt_relations,
            k=k
        )
        mean_recall_results_all[f"mean_recall@{k}"] = compute_mean_recall_at_k(
            per_image_triplets,
            gt_relations,
            k=k
        )
    
    # 4. 保存结果
    print("\n" + "=" * 80)
    print("4. 保存结果")
    print("=" * 80)
    
    summary = {
        'k_values': effective_k_values,
        'metrics': {},
    }
    for k in effective_k_values:
        rk = recall_results_all[f"recall@{k}"]
        mk = mean_recall_results_all[f"mean_recall@{k}"]
        summary['metrics'][f'@{k}'] = {
            'recall': rk['avg_recall@k'],
            'overall_recall': rk['overall_recall@k'],
            'recall_base': rk.get('avg_recall@k_base'),
            'overall_recall_base': rk.get('overall_recall@k_base'),
            'recall_novel': rk.get('avg_recall@k_novel'),
            'overall_recall_novel': rk.get('overall_recall@k_novel'),
            'mean_recall': mk['mean_recall@k'],
            'mean_recall_base': mk.get('mean_recall@k_base'),
            'mean_recall_novel': mk.get('mean_recall@k_novel'),
            'total_images': rk['total_images'],
            'total_gt_relations': rk['total_gt_relations'],
            'total_recalled_relations': rk['total_recalled_relations'],
        }

    output_data = {
        'summary': summary,
        'recall_results': recall_results_all,
        'mean_recall_results': mean_recall_results_all,
    }
    
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)) or '.', exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 结果已保存到: {args.output_file}")
    
    # 5. 最终总结
    print("\n" + "=" * 80)
    print("最终评估结果（All / Base / Novel 谓词分类）")
    print("=" * 80)
    for k in effective_k_values:
        rk = recall_results_all[f"recall@{k}"]
        mk = mean_recall_results_all[f"mean_recall@{k}"]
        print(f"\n  Recall@{k}:")
        print(f"    [All]   平均: {rk['avg_recall@k']:.4f}, 总体: {rk['overall_recall@k']:.4f}, 召回 {rk['total_recalled_relations']}/{rk['total_gt_relations']}")
        if rk.get('total_gt_base', 0) > 0:
            print(f"    [Base]  平均: {rk['avg_recall@k_base']:.4f}, 总体: {rk['overall_recall@k_base']:.4f}, 召回 {rk['total_recalled_base']}/{rk['total_gt_base']}")
        if rk.get('total_gt_novel', 0) > 0:
            print(f"    [Novel] 平均: {rk['avg_recall@k_novel']:.4f}, 总体: {rk['overall_recall@k_novel']:.4f}, 召回 {rk['total_recalled_novel']}/{rk['total_gt_novel']}")
        print(f"  Mean Recall@{k}:")
        print(f"    [All]   {mk['mean_recall@k']:.4f} ({mk['mean_recall@k']*100:.2f}%), 有效谓词: {mk['num_valid_predicates']}/{mk['total_predicates']}")
        if mk.get('num_valid_predicates_base', 0) > 0:
            print(f"    [Base]  {mk['mean_recall@k_base']:.4f} ({mk['mean_recall@k_base']*100:.2f}%), 有效谓词: {mk['num_valid_predicates_base']}")
        if mk.get('num_valid_predicates_novel', 0) > 0:
            print(f"    [Novel] {mk['mean_recall@k_novel']:.4f} ({mk['mean_recall@k_novel']*100:.2f}%), 有效谓词: {mk['num_valid_predicates_novel']}")
        print("-" * 80)
    print("=" * 80)
    print("\n✅ 评估完成!")


if __name__ == '__main__':
    main()
