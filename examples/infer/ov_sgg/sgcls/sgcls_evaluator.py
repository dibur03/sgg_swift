"""
SGCLS 场景图评估器 - 解决组合爆炸问题

此脚本实现完整的 SGCLS 设置下的场景图评估：
1. 加载物体分类结果（Top-3 类别）
2. 加载关系预测结果（Stage1/Stage3 的 50 个谓词分数）
3. 解决组合爆炸：使用 Top-K 物体 + 50 谓词策略
4. 计算 triple_score = rel_score × obj_score × obj_score
5. 计算 Recall@100 / Mean Recall@100

关键设计（避免组合爆炸）：
- 不枚举 150×150 类别组合
- 只组合 Top-3 × Top-3 类别对
- 每个 pair 最多 9 × 50 = 450 个候选（而非 1,125,000）
"""

import json
import argparse
import math
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Any
import os

# Base 和 Novel 类谓词分类映射（与 evaluate_with_gt.py 一致）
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
OUTPUT_BASE_DIR = "/public/home/xiaojw2025/Data/stage3"

# 默认输入文件
DEFAULT_INPUT_FILE = f"{DATASET_DIR}/test_5000_v2.json"
DEFAULT_OBJ_FILE = f"/public/home/xiaojw2025/Data/sgcls_results/stage0_acc_object_class_results.json"
DEFAULT_REL_FILE = f"/public/home/xiaojw2025/Data/stage3/qwen3vl_4b_5000_alltop1_v2.json"

# 默认输出文件
DEFAULT_OUTPUT_FILE = f"{OUTPUT_BASE_DIR}/evaluation_results.json"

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


def load_object_predictions(obj_result_file: str, topk: int = 3) -> Dict[str, List[Tuple[str, float]]]:
    """
    从物体分类结果加载每个物体的 Top-K 预测类别

    使用复合 key (image_id_obj_id) 避免 VG150 跨图 obj_id 冲突。

    Returns:
        {image_id_obj_id: [(class_name, score), ...]}  # 长度=topk，按分数降序
    """
    print(f"📖 加载物体分类结果: {obj_result_file}")
    obj_data = load_json(obj_result_file)

    obj_predictions = {}

    for pred in obj_data.get('predictions', []):
        image_id = pred.get('image_id')
        obj_id = pred.get('obj_id')
        if obj_id is None:
            continue
        # 复合 key：支持 "img_obj" 格式或 用 image_id_obj_id 构建
        key = str(obj_id) if (isinstance(obj_id, str) and '_' in str(obj_id)) else f"{image_id}_{obj_id}"

        score_dict = pred.get('score_dict', {})
        if not score_dict:
            continue

        # 按分数降序排序，取 Top-K
        sorted_scores = sorted(
            score_dict.items(),
            key=lambda x: x[1],
            reverse=True
        )[:topk]

        obj_predictions[key] = sorted_scores

    print(f"   ✓ 加载了 {len(obj_predictions)} 个物体的 Top-{topk} 预测")
    return obj_predictions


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
                'subject': cand.get('subject'),
                'object': cand.get('object'),
            })
        
        # 保存每个 pair 的预测
        for pair_key, preds in pair_candidates.items():
            pair_predictions[pair_key] = preds
    
    print(f"   ✓ 加载了 {len(pair_predictions)} 个 unique pair 的预测")
    return dict(pair_predictions)


def load_gt_data(input_file: str) -> Dict[str, List[Dict]]:
    """
    加载 GT 数据，并为每条 relation 补充 subject_class、object_class（用于 SGCLS 严格匹配）
    
    Returns:
        {image_id: [relation1, relation2, ...]}  每条 relation 含 subject_class, object_class
    """
    print(f"📖 加载 GT 数据: {input_file}")
    data = load_json(input_file)
    
    gt_relations = {}
    for img_data in data:
        image_id = str(img_data['image_id'])
        objects = img_data.get('objects', [])
        relations = img_data.get('relations', [])
        obj_id_to_class = {str(obj.get('id', '')): obj.get('class_name', '') for obj in objects}
        enriched = []
        for rel in relations:
            subj_id = str(rel.get('subject_id', ''))
            obj_id = str(rel.get('object_id', ''))
            enriched_rel = dict(rel)
            enriched_rel['subject_class'] = obj_id_to_class.get(subj_id, '')
            enriched_rel['object_class'] = obj_id_to_class.get(obj_id, '')
            enriched.append(enriched_rel)
        gt_relations[image_id] = enriched
    
    print(f"   ✓ 加载了 {len(gt_relations)} 张图片的 GT（已补充 subject/object 类别）")
    return gt_relations


# ==================== 组合爆炸解决方案 ====================

def compute_triplet_scores_topk(
    pair_predictions: Dict,
    obj_predictions: Dict[str, List[Tuple[str, float]]],
    gt_relations: Dict[str, List[Dict]],
    obj_topk: int = 3,
    co_occurrence: Dict[str, int] = None,
    co_occurrence_threshold: int = 1,
    predicate_top_ratio: float = 1.0,
    obj_score_exp: float = 1.0,
    rel_normalize: str = 'none',
    softmax_temperature: float = 0.1
) -> Dict[str, List[Dict]]:
    """
    计算所有三元组分数 - 解决组合爆炸的核心函数
    
    策略：Top-K 物体 × 50 谓词（而非 150×150×50）
    可选：基于训练集共现频率过滤不合理的 (subj, pred, obj) 组合
    可选：每 pair 只保留 top-ratio 的高置信度谓词
    
    Args:
        pair_predictions: {(img_id, subj_id, obj_id): [preds]}
        obj_predictions: {obj_id: [(class, score), ...]}
        gt_relations: {img_id: [relations]}
        obj_topk: 每个物体保留的 Top-K 类别数
        co_occurrence: 训练集共现矩阵，用于过滤
        co_occurrence_threshold: 共现频率阈值，低于此值过滤
        predicate_top_ratio: 每 pair 保留的谓词比例（默认1.0保留全部，0.5保留top-50%）
        obj_score_exp: 物体分数的指数，用于弱化物体分数作用（1.0=原样，0.5=开方，0=忽略物体分数）
    
    Returns:
        {image_id: [triplet1, triplet2, ...]}  # 所有三元组候选
    """
    print(f"\n🔧 计算三元组分数（解决组合爆炸）")
    print(f"   物体 Top-K: {obj_topk}")
    print(f"   策略: Top-{obj_topk} 物体 × 50 谓词")
    print(f"   物体分数指数: {obj_score_exp} (triple_score = rel × subj^{obj_score_exp} × obj^{obj_score_exp})")
    print(f"   关系分数归一化: {rel_normalize}" + (f" (temperature={softmax_temperature})" if rel_normalize == 'softmax' else ""))
    if co_occurrence:
        print(f"   共现过滤: 启用 (threshold={co_occurrence_threshold})")
    if predicate_top_ratio < 1.0:
        print(f"   谓词过滤: 启用 (ratio={predicate_top_ratio}, 保留 top-{int(50 * predicate_top_ratio)}/50)")
    
    # 建立 GT 完整三元组查找表（SGCLS 严格匹配：subj_class + predicate + obj_class 均需正确）
    # 键：(img_id, subj_id, obj_id, subj_class, predicate, obj_class) 与 RAHP/Pix2Graph 对齐
    gt_lookup = set()
    for img_id, relations in gt_relations.items():
        for rel in relations:
            subj_id = str(rel.get('subject_id', ''))
            obj_id = str(rel.get('object_id', ''))
            predicate = rel.get('predicate', '')
            subj_class = rel.get('subject_class', '')
            obj_class = rel.get('object_class', '')
            key = (str(img_id), subj_id, obj_id, subj_class, predicate, obj_class)
            gt_lookup.add(key)
    
    per_image_triplets = defaultdict(list)
    total_candidates = 0
    
    for (img_id, subj_id, obj_id), rel_preds in pair_predictions.items():
        # 获取两个物体的 Top-K 类别（复合 key: image_id_obj_id）
        subj_key = f"{img_id}_{subj_id}"
        obj_key = f"{img_id}_{obj_id}"
        subj_candidates = obj_predictions.get(subj_key, obj_predictions.get(subj_id, []))
        obj_candidates = obj_predictions.get(obj_key, obj_predictions.get(obj_id, []))
        
        if not subj_candidates or not obj_candidates:
            continue
        
        # 只取 Top-K
        subj_candidates = subj_candidates[:obj_topk]
        obj_candidates = obj_candidates[:obj_topk]
        
        # 谓词过滤：只保留 top-ratio 的高置信度谓词（自适应过滤）
        if predicate_top_ratio < 1.0 and rel_preds:
            rel_preds_sorted = sorted(rel_preds, key=lambda x: x.get('similarity', 0), reverse=True)
            keep_n = max(1, int(len(rel_preds_sorted) * predicate_top_ratio))
            rel_preds = rel_preds_sorted[:keep_n]
        
        # 归一化 rel_scores（与 RAHP 的 F.softmax(rel_logit, -1) 对齐）
        raw_sims = [p['similarity'] for p in rel_preds]
        if rel_normalize == 'softmax' and raw_sims:
            max_sim = max(raw_sims)
            exp_sims = [math.exp((s - max_sim) / softmax_temperature) for s in raw_sims]
            sum_exp = sum(exp_sims)
            norm_scores = [e / sum_exp for e in exp_sims]
        elif rel_normalize == 'minmax' and raw_sims:
            min_s, max_s = min(raw_sims), max(raw_sims)
            r = max_s - min_s if max_s > min_s else 1.0
            norm_scores = [(s - min_s) / r for s in raw_sims]
        else:
            norm_scores = raw_sims
        
        # 组合 Top-K × Top-K 类别对
        for subj_cls, subj_score in subj_candidates:
            for obj_cls, obj_score in obj_candidates:
                for idx, rel_pred in enumerate(rel_preds):
                    predicate = rel_pred['predicate']
                    rel_score = norm_scores[idx]
                    
                    # 共现过滤：检查 (subj_cls, predicate, obj_cls) 是否在训练集中出现过
                    if co_occurrence is not None:
                        if not is_plausible_triplet(subj_cls, predicate, obj_cls, 
                                                     co_occurrence, co_occurrence_threshold):
                            continue  # 跳过不合理的组合
                    
                    # 计算三元组分数（RAHP 公式，可选物体分数指数弱化）
                    triple_score = rel_score * (subj_score ** obj_score_exp) * (obj_score ** obj_score_exp)
                    
                    # SGCLS 严格匹配：预测的 (subj_class, predicate, obj_class) 必须与 GT 完全一致
                    gt_key = (img_id, subj_id, obj_id, subj_cls, predicate, obj_cls)
                    is_correct = gt_key in gt_lookup
                    
                    triplet = {
                        'image_id': img_id,
                        'subject_id': subj_id,
                        'object_id': obj_id,
                        'subject_class': subj_cls,  # 预测的类别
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
    
    avg_per_image = total_candidates / len(per_image_triplets) if per_image_triplets else 0
    avg_per_pair = total_candidates / len(pair_predictions) if pair_predictions else 0
    
    # 统计过滤信息
    if co_occurrence is not None:
        total_possible = len(pair_predictions) * obj_topk * obj_topk * 50  # 粗略估计
        filtered_out = total_possible - total_candidates if total_possible > total_candidates else 0
        print(f"   ✓ 共现过滤: 约 {filtered_out} 个不合理组合被过滤")
    
    print(f"   ✓ 生成 {total_candidates} 个三元组候选")
    print(f"   ✓ 平均每图: {avg_per_image:.0f} 个")
    print(f"   ✓ 平均每 pair: {avg_per_pair:.0f} 个")
    print(f"   ✓ 组合爆炸避免:")
    print(f"      暴力枚举: 150×150×50 = 1,125,000 / pair")
    print(f"      本方案: {obj_topk}×{obj_topk}×50 = {obj_topk*obj_topk*50} / pair")
    print(f"      缩减比例: {1125000 / (obj_topk*obj_topk*50):.0f}x")
    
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
    
    严格 SGCLS 模式（strict_mode=True）：
    - 三元组匹配要求：
      1. 主体类别 == 预测类别（Top-K 中的一个）
      2. 谓词 == GT 谓词
      3. 客体类别 == 预测类别
      4. bbox IoU >= 0.5（sgcls 下 bbox 是 GT，自动满足）
    
    Args:
        per_image_triplets: {img_id: [triplets]}
        gt_relations: {img_id: [gt_rels]}
        k: Top-K
        strict_mode: 是否使用严格 SGCLS 匹配
    
    Returns:
        评估结果字典（含 all/base/novel 分类统计）
    """
    print(f"\n📊 计算 Recall@{k} (严格 SGCLS 模式: {strict_mode})")
    
    per_image_results = []
    total_recalled = 0
    total_gt = 0
    total_recalled_base = 0
    total_gt_base = 0
    total_recalled_novel = 0
    total_gt_novel = 0
    image_recalls_base = []
    image_recalls_novel = []
    
    for img_id, gt_rels in gt_relations.items():
        triplets = per_image_triplets.get(img_id, [])
        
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
        
        if not gt_set:
            continue
        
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
    计算 Mean Recall@K（参考 evaluate_with_gt.py）：
    1) 先在每张图上计算每个谓词的 recall
    2) 再对每个谓词在所有出现过该谓词的图片上取平均
    3) 最后对谓词求平均得到 mR
    """
    print(f"\n📊 计算 Mean Recall@{k}")

    # 构建每张图 GT 谓词集合：img -> predicate -> set((subj_id,obj_id,predicate))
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

    # 每个谓词收集“每图recall”
    predicate_recall_collect = {p: [] for p in sorted(all_predicates)}
    predicate_hit_total = {p: {'hit': 0, 'total': 0} for p in sorted(all_predicates)}

    for img_id in gt_predicates_by_image:
        gt_pred_map = gt_predicates_by_image[img_id]
        if not gt_pred_map:
            continue
        triplets = per_image_triplets.get(img_id, [])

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

    # VG150 共 50 个谓词，与 RAHP 对齐：未在测试集出现的谓词 recall=0 仍参与平均
    NUM_PREDICATES = 50
    all_predicate_names = sorted(PREDICATE_CATEGORY_MAPPING.keys())

    per_predicate_recall = {}
    valid_recalls = []
    valid_recalls_base = []
    valid_recalls_novel = []
    for predicate in all_predicate_names:
        recalls = predicate_recall_collect.get(predicate, [])
        if not recalls:
            avg_recall = 0.0
            hit, total = 0, 0
        else:
            avg_recall = sum(recalls) / len(recalls)
            stats = predicate_hit_total.get(predicate, {'hit': 0, 'total': 0})
            hit, total = stats['hit'], stats['total']
        category = PREDICATE_CATEGORY_MAPPING.get(predicate, 'base')
        per_predicate_recall[predicate] = {
            'recall': avg_recall,
            'hit': hit,
            'total': total,
            'category': category,
        }
        valid_recalls.append(avg_recall)
        if category == 'base':
            valid_recalls_base.append(avg_recall)
        else:
            valid_recalls_novel.append(avg_recall)

    num_base_predicates = len([p for p in all_predicate_names if PREDICATE_CATEGORY_MAPPING.get(p) == 'base'])
    num_novel_predicates = len([p for p in all_predicate_names if PREDICATE_CATEGORY_MAPPING.get(p) == 'novel'])
    mean_recall = sum(valid_recalls) / NUM_PREDICATES
    mean_recall_base = sum(valid_recalls_base) / num_base_predicates if num_base_predicates else 0.0
    mean_recall_novel = sum(valid_recalls_novel) / num_novel_predicates if num_novel_predicates else 0.0

    print(f"   ✓ [All]   Mean Recall@{k}: {mean_recall:.4f} ({mean_recall*100:.2f}%), 谓词数: {NUM_PREDICATES} (与 RAHP 对齐)")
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
        'total_predicates': NUM_PREDICATES,
        'per_predicate_recall': per_predicate_recall,
    }


# ==================== Oracle Recall 诊断 ====================

def compute_oracle_recall(
    per_image_triplets: Dict[str, List[Dict]],
    gt_relations: Dict[str, List[Dict]]
) -> Dict[str, Any]:
    """
    计算 Oracle Recall（理论上限）：不考虑 Top-K 限制和排序，
    只要候选池中存在正确三元组就算命中。
    用于诊断瓶颈：如果 Oracle 很高但实际 R@K 很低 → 排序问题；
    如果 Oracle 也很低 → 候选生成问题（物体分类/谓词预测质量不足）。
    """
    total_gt = 0
    total_oracle_hit = 0
    total_gt_base = 0
    total_oracle_hit_base = 0
    total_gt_novel = 0
    total_oracle_hit_novel = 0

    for img_id, gt_rels in gt_relations.items():
        gt_set = set()
        gt_set_base = set()
        gt_set_novel = set()
        for rel in gt_rels:
            key = (str(rel.get('subject_id', '')), str(rel.get('object_id', '')), rel.get('predicate', ''))
            gt_set.add(key)
            cat = PREDICATE_CATEGORY_MAPPING.get(rel.get('predicate', ''), 'base')
            if cat == 'base':
                gt_set_base.add(key)
            else:
                gt_set_novel.add(key)

        triplets = per_image_triplets.get(img_id, [])
        correct_set = set()
        correct_set_base = set()
        correct_set_novel = set()
        for t in triplets:
            if t['is_correct']:
                key = (t['subject_id'], t['object_id'], t['predicate'])
                correct_set.add(key)
                cat = PREDICATE_CATEGORY_MAPPING.get(t['predicate'], 'base')
                if cat == 'base':
                    correct_set_base.add(key)
                else:
                    correct_set_novel.add(key)

        total_gt += len(gt_set)
        total_oracle_hit += len(gt_set & correct_set)
        total_gt_base += len(gt_set_base)
        total_oracle_hit_base += len(gt_set_base & correct_set_base)
        total_gt_novel += len(gt_set_novel)
        total_oracle_hit_novel += len(gt_set_novel & correct_set_novel)

    oracle = total_oracle_hit / total_gt if total_gt else 0
    oracle_base = total_oracle_hit_base / total_gt_base if total_gt_base else 0
    oracle_novel = total_oracle_hit_novel / total_gt_novel if total_gt_novel else 0

    print(f"\n🔮 Oracle Recall (理论上限，不限 K):")
    print(f"   [All]   {oracle:.4f} ({oracle*100:.2f}%), 可召回: {total_oracle_hit}/{total_gt}")
    print(f"   [Base]  {oracle_base:.4f} ({oracle_base*100:.2f}%), 可召回: {total_oracle_hit_base}/{total_gt_base}")
    print(f"   [Novel] {oracle_novel:.4f} ({oracle_novel*100:.2f}%), 可召回: {total_oracle_hit_novel}/{total_gt_novel}")

    return {
        'oracle_recall': oracle,
        'oracle_recall_base': oracle_base,
        'oracle_recall_novel': oracle_novel,
        'oracle_hit': total_oracle_hit,
        'oracle_hit_base': total_oracle_hit_base,
        'oracle_hit_novel': total_oracle_hit_novel,
        'total_gt': total_gt,
    }


# ==================== 谓词去重 + Graph Constraint ====================

def apply_predicate_dedup(per_image_triplets: Dict[str, List[Dict]]) -> Dict[str, List[Dict]]:
    """
    谓词去重：对每个 (subj_id, obj_id, predicate) 只保留 triple_score 最高的类别组合。
    与 RAHP 的 nogc 模式对齐：每个 pair 最多 50 个候选（每个谓词一个最优类别组合），
    而非 obj_topk^2 × 50 个冗余候选。
    """
    deduped = {}
    total_before = 0
    total_after = 0
    for img_id, triplets in per_image_triplets.items():
        total_before += len(triplets)
        best = {}
        for t in triplets:
            key = (t['subject_id'], t['object_id'], t['predicate'])
            if key not in best or t['triple_score'] > best[key]['triple_score']:
                best[key] = t
        deduped[img_id] = list(best.values())
        total_after += len(deduped[img_id])

    avg_before = total_before / len(deduped) if deduped else 0
    avg_after = total_after / len(deduped) if deduped else 0
    print(f"\n🔧 谓词去重 (每 pair × predicate 保留最优类别组合):")
    print(f"   候选数: {total_before} → {total_after}")
    print(f"   平均每图: {avg_before:.0f} → {avg_after:.0f}")
    return deduped


def apply_graph_constraint(per_image_triplets: Dict[str, List[Dict]]) -> Dict[str, List[Dict]]:
    """
    Graph Constraint (gc): 每个 (subj_id, obj_id) pair 只保留 triple_score 最高的一个三元组。
    与 RAHP/Neural-MOTIFS/Pix2Graph 的标准 R@K 评估对齐。

    在标准 SGG 中，gc 模式要求每个 pair 只预测一个 predicate（argmax）。
    这里等价实现：在所有 (subj_cls, obj_cls, predicate) 组合中选最高分的。
    """
    gc_triplets = {}
    total_before = 0
    total_after = 0
    for img_id, triplets in per_image_triplets.items():
        total_before += len(triplets)
        sorted_triplets = sorted(triplets, key=lambda x: x['triple_score'], reverse=True)
        seen_pairs = set()
        filtered = []
        for t in sorted_triplets:
            pair_key = (t['subject_id'], t['object_id'])
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                filtered.append(t)
        gc_triplets[img_id] = filtered
        total_after += len(filtered)

    avg_before = total_before / len(gc_triplets) if gc_triplets else 0
    avg_after = total_after / len(gc_triplets) if gc_triplets else 0
    print(f"\n🔗 Graph Constraint 过滤:")
    print(f"   候选数: {total_before} → {total_after} (每 pair 保留 1 个最优三元组)")
    print(f"   平均每图: {avg_before:.0f} → {avg_after:.0f}")
    return gc_triplets


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(
        description='SGCLS 场景图评估器 - 解决组合爆炸问题'
    )
    parser.add_argument(
        '--obj_file',
        type=str,
        default=DEFAULT_OBJ_FILE,
        help=f'物体分类结果文件路径（predict_object_class_recall.py 的输出）(默认: {DEFAULT_OBJ_FILE})'
    )
    parser.add_argument(
        '--rel_file',
        type=str,
        default=DEFAULT_REL_FILE,
        help=f'关系预测结果文件路径（Stage1 或 Stage3 的输出）(默认: {DEFAULT_REL_FILE})'
    )
    parser.add_argument(
        '--input_file',
        type=str,
        default=DEFAULT_INPUT_FILE,
        help=f'原始输入文件路径（VG150 测试数据）(默认: {DEFAULT_INPUT_FILE})'
    )
    parser.add_argument(
        '--output_file',
        type=str,
        default=DEFAULT_OUTPUT_FILE,
        help=f'输出结果文件路径 (默认: {DEFAULT_OUTPUT_FILE})'
    )
    parser.add_argument(
        '--obj_topk',
        type=int,
        default=3,
        help='每个物体保留的 Top-K 类别数（默认: 2，实验显示 topk=2 在 R@100/mR@100 上最优）'
    )
    parser.add_argument(
        '--k_values',
        type=int,
        nargs='+',
        default=[20, 50, 100],
        help='计算 Recall/mR 的 K 值列表（默认: 20 50 100）'
    )
    parser.add_argument(
        '--topk',
        type=int,
        default=None,
        help='兼容旧参数：仅计算单个 K（会覆盖 --k_values）'
    )
    parser.add_argument(
        '--strict_mode',
        action='store_true',
        default=True,
        help='使用严格 SGCLS 匹配模式（默认: True）'
    )
    parser.add_argument(
        '--co_occurrence_file',
        type=str,
        default=DEFAULT_CO_OCCURRENCE_FILE,
        help=f'共现矩阵文件路径（用于过滤不合理的三元组，默认: {DEFAULT_CO_OCCURRENCE_FILE}）'
    )
    parser.add_argument(
        '--co_occurrence_threshold',
        type=int,
        default=0,
        help='共现频率阈值，低于此值的 (subj, pred, obj) 组合被过滤（默认: 1，设为0禁用过滤）'
    )
    parser.add_argument(
        '--predicate_top_ratio',
        type=float,
        default=1.0,
        help='每 pair 保留的谓词比例（默认: 1.0 保留全部，0.5 保留相似度 top-50%%，用于消融实验）'
    )
    parser.add_argument(
        '--obj_score_exp',
        type=float,
        default=1.0,
        help='物体分数的指数，用于弱化物体分数在 triple_score 中的作用（1.0=原样，0.5=开方弱化，0=忽略物体分数，默认: 1.0）'
    )
    parser.add_argument(
        '--rel_normalize',
        type=str,
        choices=['none', 'softmax', 'minmax'],
        default='none',
        help='关系分数归一化方法（none=原始分数，softmax=softmax归一化与RAHP对齐，minmax=最小最大归一化，默认: none）'
    )
    parser.add_argument(
        '--softmax_temperature',
        type=float,
        default=0.1,
        help='softmax 归一化的温度参数，越小越尖锐（默认: 0.1）'
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("SGCLS 场景图评估器")
    print("=" * 80)
    print(f"\n配置:")
    print(f"  物体分类结果: {args.obj_file}")
    print(f"  关系预测结果: {args.rel_file}")
    print(f"  原始输入文件: {args.input_file}")
    print(f"  物体 Top-K: {args.obj_topk}")
    if args.co_occurrence_threshold > 0:
        print(f"  共现过滤: 启用 (文件={args.co_occurrence_file}, threshold={args.co_occurrence_threshold})")
    else:
        print(f"  共现过滤: 禁用")
    if args.predicate_top_ratio < 1.0:
        print(f"  谓词过滤: 启用 (ratio={args.predicate_top_ratio}, 每 pair 保留 top-{int(args.predicate_top_ratio*100)}%)")
    else:
        print(f"  谓词过滤: 禁用 (保留全部谓词)")
    print(f"  物体分数指数: {args.obj_score_exp} (triple_score = rel × subj^{args.obj_score_exp} × obj^{args.obj_score_exp})")
    norm_desc = args.rel_normalize
    if args.rel_normalize == 'softmax':
        norm_desc += f" (temperature={args.softmax_temperature})"
    print(f"  关系分数归一化: {norm_desc}")
    effective_k_values = args.k_values
    if args.topk is not None:
        effective_k_values = [args.topk]
    effective_k_values = sorted({int(k) for k in effective_k_values if int(k) > 0})
    if not effective_k_values:
        raise ValueError("k_values 不能为空且必须为正整数")
    print(f"  Recall/mR@K: {effective_k_values}")
    print(f"  严格模式: {args.strict_mode}")
    print(f"  输出文件: {args.output_file}")
    print("=" * 80)
    
    # 1. 加载数据
    print("\n" + "=" * 80)
    print("1. 加载数据")
    print("=" * 80)
    
    obj_predictions = load_object_predictions(args.obj_file, topk=args.obj_topk)
    pair_predictions = load_relation_predictions(args.rel_file)
    gt_relations = load_gt_data(args.input_file)
    
    # 加载共现矩阵（如果启用过滤）
    co_occurrence = None
    if args.co_occurrence_threshold > 0:
        co_occurrence = load_co_occurrence_matrix(args.co_occurrence_file)
    
    # 2. 计算三元组分数（解决组合爆炸）
    print("\n" + "=" * 80)
    print("2. 计算三元组分数")
    print("=" * 80)
    
    per_image_triplets = compute_triplet_scores_topk(
        pair_predictions,
        obj_predictions,
        gt_relations,
        obj_topk=args.obj_topk,
        co_occurrence=co_occurrence,
        co_occurrence_threshold=args.co_occurrence_threshold,
        predicate_top_ratio=args.predicate_top_ratio,
        obj_score_exp=args.obj_score_exp,
        rel_normalize=args.rel_normalize,
        softmax_temperature=args.softmax_temperature
    )
    
    # 2b. Oracle Recall 诊断
    oracle_info = compute_oracle_recall(per_image_triplets, gt_relations)

    # 3. 谓词去重 + Graph Constraint + 计算评估指标
    print("\n" + "=" * 80)
    print("3. 计算评估指标 (gc: Graph Constraint / nogc: No Graph Constraint)")
    print("=" * 80)

    deduped_triplets = apply_predicate_dedup(per_image_triplets)
    gc_triplets = apply_graph_constraint(deduped_triplets)

    all_results = {}
    for mode_name, mode_triplets in [('gc', gc_triplets), ('nogc', per_image_triplets)]:
        mode_label = "Graph Constraint (标准 R@K)" if mode_name == 'gc' else "No Graph Constraint (ng-R@K)"
        print(f"\n{'─' * 40}")
        print(f"  模式: {mode_label}")
        print(f"{'─' * 40}")

        recall_results = {}
        mean_recall_results = {}
        for k in effective_k_values:
            recall_results[f"recall@{k}"] = compute_recall_at_k(
                mode_triplets, gt_relations, k=k, strict_mode=args.strict_mode
            )
            mean_recall_results[f"mean_recall@{k}"] = compute_mean_recall_at_k(
                mode_triplets, gt_relations, k=k
            )
        all_results[mode_name] = {
            'recall_results': recall_results,
            'mean_recall_results': mean_recall_results,
        }

    # 4. 保存结果
    print("\n" + "=" * 80)
    print("4. 保存结果")
    print("=" * 80)

    summary = {'k_values': effective_k_values, 'metrics': {}}
    for mode_name in ['gc', 'nogc']:
        recall_results = all_results[mode_name]['recall_results']
        mean_recall_results = all_results[mode_name]['mean_recall_results']
        mode_metrics = {}
        for k in effective_k_values:
            rk = recall_results[f"recall@{k}"]
            mk = mean_recall_results[f"mean_recall@{k}"]
            mode_metrics[f'@{k}'] = {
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
        summary['metrics'][mode_name] = mode_metrics

    output_data = {
        'summary': summary,
        'gc': all_results['gc'],
        'nogc': all_results['nogc'],
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)) or '.', exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\n  结果已保存到: {args.output_file}")

    # 5. 最终总结
    print("\n" + "=" * 80)
    print("最终评估结果 (All / Base / Novel)")
    print("=" * 80)
    for mode_name in ['gc', 'nogc']:
        mode_label = "Graph Constraint (标准 R@K / mR@K)" if mode_name == 'gc' else "No Graph Constraint (ng-R@K / ng-mR@K)"
        recall_results = all_results[mode_name]['recall_results']
        mean_recall_results = all_results[mode_name]['mean_recall_results']
        prefix = "R" if mode_name == 'gc' else "ng-R"
        mprefix = "mR" if mode_name == 'gc' else "ng-mR"
        print(f"\n  >>> {mode_label}")
        for k in effective_k_values:
            rk = recall_results[f"recall@{k}"]
            mk = mean_recall_results[f"mean_recall@{k}"]
            print(f"    {prefix}@{k}:")
            print(f"      [All]   {rk['avg_recall@k']:.4f}  (总体: {rk['overall_recall@k']:.4f}, 召回 {rk['total_recalled_relations']}/{rk['total_gt_relations']})")
            if rk.get('total_gt_base', 0) > 0:
                print(f"      [Base]  {rk['avg_recall@k_base']:.4f}  (总体: {rk['overall_recall@k_base']:.4f}, 召回 {rk['total_recalled_base']}/{rk['total_gt_base']})")
            if rk.get('total_gt_novel', 0) > 0:
                print(f"      [Novel] {rk['avg_recall@k_novel']:.4f}  (总体: {rk['overall_recall@k_novel']:.4f}, 召回 {rk['total_recalled_novel']}/{rk['total_gt_novel']})")
            print(f"    {mprefix}@{k}:")
            print(f"      [All]   {mk['mean_recall@k']:.4f} ({mk['mean_recall@k']*100:.2f}%)")
            if mk.get('num_valid_predicates_base', 0) > 0:
                print(f"      [Base]  {mk['mean_recall@k_base']:.4f} ({mk['mean_recall@k_base']*100:.2f}%)")
            if mk.get('num_valid_predicates_novel', 0) > 0:
                print(f"      [Novel] {mk['mean_recall@k_novel']:.4f} ({mk['mean_recall@k_novel']*100:.2f}%)")
        print(f"  {'─' * 76}")
    print("=" * 80)
    print("\n  评估完成!")


if __name__ == '__main__':
    main()
