"""
场景图分数融合脚本 - 优雅解决组合爆炸问题

结合 predict_object_class_recall.py 和 predict_scene_graph_recall_stage3.py 的输出，
使用 Top-K 物体类别 + 50 谓词的策略，避免 150×50×150 的组合爆炸。

计算逻辑（参照 RAHP）：
    triple_score = rel_score × obj_sub_score × obj_obj_score

作者: AI Assistant
"""

import json
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple, Any

# ==================== 默认路径配置 ====================
# 数据目录
OUTPUT_BASE_DIR = "/public/home/xiaojw2025/Data/sgcls_results"

# 默认输入文件
DEFAULT_OBJ_FILE = f"{OUTPUT_BASE_DIR}/stage0_object_class_results.json"
DEFAULT_REL_FILE = f"{OUTPUT_BASE_DIR}/stage3_final_relation_results.json"

# 默认输出文件
DEFAULT_OUTPUT_FILE = f"{OUTPUT_BASE_DIR}/combined_evaluation_results.json"


def load_json(path: str) -> Dict:
    """加载 JSON 文件"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_obj_topk(obj_results: Dict, topk: int = 3) -> Dict[str, List[Tuple[str, float]]]:
    """
    从物体分类结果中提取每个物体的 top-K 类别

    使用复合 key (image_id_obj_id) 避免 VG150 跨图 obj_id 冲突。

    Returns:
        {image_id_obj_id: [(class_name, score), ...]}  # 长度=topk
    """
    obj_topk_map = {}

    for pred in obj_results.get('predictions', []):
        image_id = pred.get('image_id')
        obj_id = pred.get('obj_id')
        if obj_id is None:
            continue
        key = str(obj_id) if (isinstance(obj_id, str) and '_' in str(obj_id)) else f"{image_id}_{obj_id}"

        score_dict = pred.get('score_dict', {})
        if not score_dict:
            continue

        sorted_scores = sorted(
            score_dict.items(),
            key=lambda x: x[1],
            reverse=True
        )[:topk]

        obj_topk_map[key] = sorted_scores

    return obj_topk_map


def group_relations_by_pair(rel_results: Dict) -> Dict[Tuple[str, str, str], List[Dict]]:
    """
    将关系预测结果按 (img_id, subj_id, obj_id) 分组

    使用 (img_id, subj_id, obj_id) 避免跨图 pair 合并。

    Returns:
        {(img_id, subj_id, obj_id): [cand1, cand2, ...]}  # 每个 cand 是 50 个谓词之一
    """
    pair_to_candidates = defaultdict(list)

    candidates_dict = rel_results.get('per_image_all_candidates') or rel_results.get('per_image_candidates', {})
    for img_id, candidates in candidates_dict.items():
        for cand in candidates:
            subj_id = str(cand.get('subject_id', ''))
            obj_id = str(cand.get('object_id', ''))

            if not subj_id or not obj_id:
                continue

            key = (str(img_id), subj_id, obj_id)
            pair_to_candidates[key].append(cand)

    return dict(pair_to_candidates)


def compute_triplet_scores(
    pair_to_candidates: Dict,
    obj_topk_map: Dict,
    obj_topk: int = 3
) -> List[Dict]:
    """
    计算所有三元组分数

    策略：对每个 pair，组合 top-K 物体类别 × 50 个谓词
    复杂度：O(N_pair × obj_topk × 50 × obj_topk)

    pair_to_candidates key: (img_id, subj_id, obj_id)

    Returns:
        所有三元组候选列表，按 triple_score 降序排列
    """
    all_triplets = []

    for pair_key, candidates in pair_to_candidates.items():
        if len(pair_key) == 3:
            img_id, subj_id, obj_id = pair_key
        else:
            subj_id, obj_id = pair_key
            img_id = None
        # 获取两个物体的 top-K 类别（复合 key）
        subj_key = f"{img_id}_{subj_id}" if img_id else subj_id
        obj_key = f"{img_id}_{obj_id}" if img_id else obj_id
        subj_candidates = obj_topk_map.get(subj_key, obj_topk_map.get(subj_id, []))
        obj_candidates = obj_topk_map.get(obj_key, obj_topk_map.get(obj_id, []))
        
        if not subj_candidates or not obj_candidates:
            continue
        
        # 遍历该 pair 的所有谓词预测（最多 50 个）
        for cand in candidates:
            predicate = cand.get('predicted_predicate', '')
            rel_score = cand.get('similarity', 0.0)
            
            # 组合 top-K × top-K 类别对
            for subj_cls, subj_score in subj_candidates:
                for obj_cls, obj_score in obj_candidates:
                    # RAHP 风格的三元组分数
                    triple_score = rel_score * subj_score * obj_score
                    
                    all_triplets.append({
                        'subj_id': subj_id,
                        'subj_class': subj_cls,
                        'subj_score': subj_score,
                        'obj_id': obj_id,
                        'obj_class': obj_cls,
                        'obj_score': obj_score,
                        'predicate': predicate,
                        'rel_score': rel_score,
                        'triple_score': triple_score,
                        'has_gt': cand.get('has_gt', False),
                        'is_correct': cand.get('is_correct', False),
                        'gt_predicate': cand.get('gt_predicate'),
                        'image_id': img_id or cand.get('image_id'),
                    })
    
    # 按 triple_score 降序排序
    all_triplets.sort(key=lambda x: x['triple_score'], reverse=True)
    
    return all_triplets


def compute_recall_at_k(
    triplets: List[Dict],
    k: int = 100
) -> Dict[str, Any]:
    """
    计算 Recall@K
    
    逻辑：
    1. 取 top-K 个三元组（按 triple_score）
    2. 统计其中命中 GT 的数量（去重）
    3. Recall = 命中数 / 总 GT 数
    """
    # 获取所有 GT 关系
    gt_relations = set()
    for t in triplets:
        if t['has_gt'] and t['gt_predicate']:
            # 用 (img_id, subj_id, obj_id, gt_predicate) 唯一标识 GT
            key = (
                t['image_id'],
                t['subj_id'],
                t['obj_id'],
                t['gt_predicate']
            )
            gt_relations.add(key)
    
    total_gt = len(gt_relations)
    
    if total_gt == 0:
        return {
            'recall@k': 0.0,
            'k': k,
            'hit': 0,
            'total_gt': 0,
            'total_candidates': len(triplets)
        }
    
    # 取 top-K
    top_k = triplets[:k]
    actual_k = len(top_k)
    
    # 统计命中的 GT（去重）
    recalled_gt = set()
    for t in top_k:
        if t['is_correct'] and t['has_gt']:
            key = (
                t['image_id'],
                t['subj_id'],
                t['obj_id'],
                t['gt_predicate']
            )
            recalled_gt.add(key)
    
    hit = len(recalled_gt)
    recall = hit / total_gt
    
    return {
        'recall@k': recall,
        'k': k,
        'hit': hit,
        'total_gt': total_gt,
        'actual_k': actual_k,
        'total_candidates': len(triplets)
    }


def compute_mean_recall_per_predicate(
    triplets: List[Dict],
    k: int = 100
) -> Dict[str, Any]:
    """
    计算 Mean Recall@K（按谓词类别平均）
    """
    # 统计每个谓词的 GT 总数和命中数
    predicate_stats = defaultdict(lambda: {'hit': 0, 'total': 0, 'recalled': set()})
    
    # 第一遍：统计所有 GT
    for t in triplets:
        if t['has_gt'] and t['gt_predicate']:
            pred = t['gt_predicate']
            key = (t['image_id'], t['subj_id'], t['obj_id'])
            
            # 每个 GT 关系只算一次
            if key not in predicate_stats[pred]['recalled']:
                predicate_stats[pred]['total'] += 1
                predicate_stats[pred]['recalled'].add(key)
    
    # 取 top-K
    top_k = triplets[:k]
    
    # 第二遍：统计 top-K 中命中的
    already_recalled = set()
    for t in top_k:
        if t['is_correct'] and t['has_gt']:
            pred = t['gt_predicate']
            key = (t['image_id'], t['subj_id'], t['obj_id'])
            
            if key not in already_recalled:
                predicate_stats[pred]['hit'] += 1
                already_recalled.add(key)
    
    # 计算每个谓词的 recall
    per_predicate_recall = {}
    valid_recalls = []
    
    for pred, stats in predicate_stats.items():
        if stats['total'] > 0:
            recall = stats['hit'] / stats['total']
            per_predicate_recall[pred] = {
                'recall': recall,
                'hit': stats['hit'],
                'total': stats['total']
            }
            valid_recalls.append(recall)
    
    mean_recall = sum(valid_recalls) / len(valid_recalls) if valid_recalls else 0.0
    
    return {
        'mean_recall@k': mean_recall,
        'k': k,
        'num_valid_predicates': len(valid_recalls),
        'per_predicate_recall': per_predicate_recall
    }


def main():
    parser = argparse.ArgumentParser(
        description='融合物体分类和关系预测结果，计算场景图 Recall'
    )
    parser.add_argument(
        '--obj_file',
        type=str,
        default=DEFAULT_OBJ_FILE,
        help=f'物体分类结果文件路径 (predict_object_class_recall.py 的输出) (默认: {DEFAULT_OBJ_FILE})'
    )
    parser.add_argument(
        '--rel_file',
        type=str,
        default=DEFAULT_REL_FILE,
        help=f'关系预测结果文件路径 (predict_scene_graph_recall_stage3.py 的输出) (默认: {DEFAULT_REL_FILE})'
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
        help='每个物体保留的 top 类别数 (默认: 3)'
    )
    parser.add_argument(
        '--topk',
        type=int,
        default=100,
        help='计算 Recall@K 的 K 值 (默认: 100)'
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("场景图分数融合 - 解决组合爆炸问题")
    print("=" * 80)
    print(f"\n配置:")
    print(f"  物体分类结果: {args.obj_file}")
    print(f"  关系预测结果: {args.rel_file}")
    print(f"  物体 Top-K: {args.obj_topk}")
    print(f"  Recall@K: K={args.topk}")
    print(f"  输出文件: {args.output_file}")
    
    # 1. 加载结果文件
    print("\n" + "=" * 80)
    print("1. 加载结果文件...")
    print("=" * 80)
    
    obj_results = load_json(args.obj_file)
    rel_results = load_json(args.rel_file)
    
    print(f"  ✓ 物体分类结果: {len(obj_results.get('predictions', []))} 个预测")
    cand_dict = rel_results.get('per_image_all_candidates') or rel_results.get('per_image_candidates', {})
    print(f"  ✓ 关系预测结果: {len(cand_dict)} 张图片")
    
    # 2. 提取每个物体的 top-K 类别
    print("\n" + "=" * 80)
    print(f"2. 提取每个物体的 Top-{args.obj_topk} 类别...")
    print("=" * 80)
    
    obj_topk_map = extract_obj_topk(obj_results, topk=args.obj_topk)
    print(f"  ✓ 处理了 {len(obj_topk_map)} 个物体")
    
    # 3. 按 pair 分组关系预测
    print("\n" + "=" * 80)
    print("3. 按 pair 分组关系预测...")
    print("=" * 80)
    
    pair_to_candidates = group_relations_by_pair(rel_results)
    print(f"  ✓ 共有 {len(pair_to_candidates)} 个唯一的 (subj, obj) pair")
    
    # 4. 计算三元组分数
    print("\n" + "=" * 80)
    print("4. 计算三元组分数...")
    print("=" * 80)
    
    all_triplets = compute_triplet_scores(
        pair_to_candidates,
        obj_topk_map,
        obj_topk=args.obj_topk
    )
    
    print(f"  ✓ 生成 {len(all_triplets)} 个三元组候选")
    print(f"  ✓ 每个 pair 平均: {len(all_triplets) / max(len(pair_to_candidates), 1):.1f} 个候选")
    print(f"  ✓ 复杂度对比:")
    print(f"      暴力枚举 (150×50×150): 1,125,000 / pair")
    print(f"      本方案 ({args.obj_topk}×50×{args.obj_topk}): {args.obj_topk * 50 * args.obj_topk} / pair")
    print(f"      缩减比例: {1125000 / (args.obj_topk * 50 * args.obj_topk):.0f}x")
    
    # 5. 计算 Recall@K
    print("\n" + "=" * 80)
    print(f"5. 计算 Recall@{args.topk}...")
    print("=" * 80)
    
    recall_results = compute_recall_at_k(all_triplets, k=args.topk)
    
    print(f"  ✓ Recall@{args.topk}: {recall_results['recall@k']:.4f} ({recall_results['recall@k']*100:.2f}%)")
    print(f"  ✓ 命中: {recall_results['hit']}/{recall_results['total_gt']}")
    print(f"  ✓ 实际使用候选数: {recall_results['actual_k']}")
    
    # 6. 计算 Mean Recall@K
    print("\n" + "=" * 80)
    print(f"6. 计算 Mean Recall@{args.topk}...")
    print("=" * 80)
    
    mean_recall_results = compute_mean_recall_per_predicate(all_triplets, k=args.topk)
    
    print(f"  ✓ Mean Recall@{args.topk}: {mean_recall_results['mean_recall@k']:.4f} ({mean_recall_results['mean_recall@k']*100:.2f}%)")
    print(f"  ✓ 有效谓词类别数: {mean_recall_results['num_valid_predicates']}")
    
    # 显示 top/bottom 谓词
    sorted_predicates = sorted(
        mean_recall_results['per_predicate_recall'].items(),
        key=lambda x: x[1]['recall'],
        reverse=True
    )
    
    print(f"\n  Top-5 表现最好的谓词:")
    for i, (pred, stats) in enumerate(sorted_predicates[:5], 1):
        print(f"    {i}. {pred:20s}: R={stats['recall']:.4f} ({stats['hit']}/{stats['total']})")
    
    if len(sorted_predicates) > 5:
        print(f"\n  Bottom-5 表现最差的谓词:")
        for i, (pred, stats) in enumerate(sorted_predicates[-5:], 1):
            print(f"    {i}. {pred:20s}: R={stats['recall']:.4f} ({stats['hit']}/{stats['total']})")
    
    # 7. 保存结果
    print("\n" + "=" * 80)
    print("7. 保存结果...")
    print("=" * 80)
    
    output_data = {
        'summary': {
            'recall@k': recall_results['recall@k'],
            'mean_recall@k': mean_recall_results['mean_recall@k'],
            'k': args.topk,
            'hit': recall_results['hit'],
            'total_gt': recall_results['total_gt'],
        },
        'per_predicate_recall': mean_recall_results['per_predicate_recall'],
    }
    
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"  ✓ 结果已保存到: {args.output_file}")
    
    print("\n" + "=" * 80)
    print("完成!")
    print("=" * 80)


if __name__ == '__main__':
    main()
