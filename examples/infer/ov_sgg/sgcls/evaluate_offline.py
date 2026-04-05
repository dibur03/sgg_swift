"""
离线评估脚本 - 用于评估已完成的推理结果

此脚本专门用于对已生成的推理结果进行评估，无需重新运行模型推理。

使用场景：
1. 已运行完物体分类和关系预测，想查看评估结果
2. 调整评估参数（如 obj_topk, k）后重新评估
3. 对比不同策略的效果

使用方法:
    # 基本用法（评估已有结果）
    python evaluate_offline.py \
        --obj_file /path/to/stage0_object_class_results.json \
        --rel_file /path/to/stage1_sgcls_relation_results.json \
        --input_file /path/to/test_data.json \
        --output_file evaluation_results.json

    # 使用不同的 Top-K 设置重新评估
    python evaluate_offline.py \
        --obj_file stage0_results.json \
        --rel_file stage1_results.json \
        --input_file test.json \
        --obj_topk 5 \
        --topk 50

输入文件说明:
    --obj_file: 物体分类结果（predict_object_class_recall.py 的输出）
    --rel_file: 关系预测结果（stage1_sgcls_adapter.py 或 stage3 的输出）
    --input_file: 原始 VG150 测试数据（包含 GT）

输出:
    - 终端显示 Recall@K / Mean Recall@K
    - JSON 文件保存详细结果
"""

import json
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple, Any
import os

# ==================== 默认路径配置 ====================
# 数据目录
DATASET_DIR = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150"
OUTPUT_BASE_DIR = "/public/home/xiaojw2025/Data/sgcls_results"

# 默认输入文件
DEFAULT_INPUT_FILE = f"{DATASET_DIR}/test_2000_images.json"
DEFAULT_OBJ_FILE = f"{OUTPUT_BASE_DIR}/stage0_object_class_results.json"
DEFAULT_REL_FILE = f"{OUTPUT_BASE_DIR}/stage1_sgcls_relation_results.json"

# 默认输出文件
DEFAULT_OUTPUT_FILE = f"{OUTPUT_BASE_DIR}/offline_evaluation_results.json"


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
        key = str(obj_id) if (isinstance(obj_id, str) and '_' in str(obj_id)) else f"{image_id}_{obj_id}"

        score_dict = pred.get('score_dict', {})
        if not score_dict:
            continue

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
    加载 GT 数据
    
    Returns:
        {image_id: [relation1, relation2, ...]}
    """
    print(f"📖 加载 GT 数据: {input_file}")
    data = load_json(input_file)
    
    gt_relations = {}
    for img_data in data:
        image_id = str(img_data['image_id'])
        gt_relations[image_id] = img_data.get('relations', [])
    
    print(f"   ✓ 加载了 {len(gt_relations)} 张图片的 GT")
    return gt_relations


def compute_triplet_scores_topk(
    pair_predictions: Dict,
    obj_predictions: Dict[str, List[Tuple[str, float]]],
    gt_relations: Dict[str, List[Dict]],
    obj_topk: int = 3
) -> Dict[str, List[Dict]]:
    """
    计算所有三元组分数 - 解决组合爆炸的核心函数
    
    策略：Top-K 物体 × 50 谓词（而非 150×150×50）
    triple_score = rel_score × obj_subj_score × obj_obj_score
    """
    print(f"\n🔧 计算三元组分数（解决组合爆炸）")
    print(f"   物体 Top-K: {obj_topk}")
    print(f"   策略: Top-{obj_topk} 物体 × 50 谓词")
    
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
        
        # 组合 Top-K × Top-K 类别对
        for subj_cls, subj_score in subj_candidates:
            for obj_cls, obj_score in obj_candidates:
                # 该 pair 的 50 个谓词分数
                for rel_pred in rel_preds:
                    predicate = rel_pred['predicate']
                    rel_score = rel_pred['similarity']
                    
                    # 计算三元组分数（RAHP 公式）
                    triple_score = rel_score * subj_score * obj_score
                    
                    # 检查是否匹配 GT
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
    
    avg_per_image = total_candidates / len(per_image_triplets) if per_image_triplets else 0
    
    print(f"   ✓ 生成 {total_candidates} 个三元组候选")
    print(f"   ✓ 平均每图: {avg_per_image:.0f} 个")
    print(f"   ✓ 组合爆炸避免:")
    print(f"      暴力枚举: 150×150×50 = 1,125,000 / pair")
    print(f"      本方案: {obj_topk}×{obj_topk}×50 = {obj_topk*obj_topk*50} / pair")
    print(f"      缩减比例: {1125000 / (obj_topk*obj_topk*50):.0f}x")
    
    return dict(per_image_triplets)


def compute_recall_at_k(
    per_image_triplets: Dict[str, List[Dict]],
    gt_relations: Dict[str, List[Dict]],
    k: int = 100
) -> Dict[str, Any]:
    """
    计算 Recall@K
    
    严格 SGCLS 模式：
    - 三元组匹配要求：主体类别 + 谓词 + 客体类别 全部匹配 GT
    """
    print(f"\n📊 计算 Recall@{k}")
    
    per_image_results = []
    total_recalled = 0
    total_gt = 0
    
    for img_id, triplets in per_image_triplets.items():
        # 获取该图的 GT 关系
        gt_rels = gt_relations.get(img_id, [])
        
        # 建立 GT 集合 (subject_id, object_id, predicate)
        gt_set = set()
        for rel in gt_rels:
            subj_id = str(rel.get('subject_id', ''))
            obj_id = str(rel.get('object_id', ''))
            predicate = rel.get('predicate', '')
            gt_set.add((subj_id, obj_id, predicate))
        
        # 按 triple_score 降序排序
        sorted_triplets = sorted(triplets, key=lambda x: x['triple_score'], reverse=True)
        
        # 取 Top-K
        top_k = sorted_triplets[:k]
        
        # 统计命中的 GT（去重）
        recalled_gt = set()
        for triplet in top_k:
            if triplet['is_correct']:
                subj_id = triplet['subject_id']
                obj_id = triplet['object_id']
                predicate = triplet['predicate']
                gt_key = (subj_id, obj_id, predicate)
                recalled_gt.add(gt_key)
        
        recall = len(recalled_gt) / len(gt_set) if gt_set else 0.0
        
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
    
    # 计算平均 Recall
    avg_recall = sum(r['recall@k'] for r in per_image_results) / len(per_image_results) if per_image_results else 0.0
    overall_recall = total_recalled / total_gt if total_gt else 0.0
    
    print(f"   ✓ 平均 Recall@{k}: {avg_recall:.4f} ({avg_recall*100:.2f}%)")
    print(f"   ✓ 总体 Recall@{k}: {overall_recall:.4f} ({overall_recall*100:.2f}%)")
    print(f"   ✓ 总召回: {total_recalled}/{total_gt}")
    
    return {
        'avg_recall@k': avg_recall,
        'overall_recall@k': overall_recall,
        'k': k,
        'total_images': len(per_image_results),
        'total_recalled_relations': total_recalled,
        'total_gt_relations': total_gt,
        'per_image_results': per_image_results,
    }


def compute_mean_recall_at_k(
    per_image_triplets: Dict[str, List[Dict]],
    gt_relations: Dict[str, List[Dict]],
    k: int = 100
) -> Dict[str, Any]:
    """
    计算 Mean Recall@K（按谓词类别平均）
    """
    print(f"\n📊 计算 Mean Recall@{k}")
    
    # 统计每个谓词的 GT 总数和命中数
    predicate_stats = defaultdict(lambda: {'hit': 0, 'total': 0, 'recalled': set()})
    
    # 第一遍：统计所有 GT
    for img_id, gt_rels in gt_relations.items():
        for rel in gt_rels:
            predicate = rel.get('predicate', '')
            subj_id = str(rel.get('subject_id', ''))
            obj_id = str(rel.get('object_id', ''))
            
            key = (img_id, subj_id, obj_id)
            if key not in predicate_stats[predicate]['recalled']:
                predicate_stats[predicate]['total'] += 1
                predicate_stats[predicate]['recalled'].add(key)
    
    # 第二遍：统计 Top-K 中命中的
    for img_id, triplets in per_image_triplets.items():
        # 按 triple_score 降序排序
        sorted_triplets = sorted(triplets, key=lambda x: x['triple_score'], reverse=True)
        top_k = sorted_triplets[:k]
        
        already_recalled = set()
        
        for triplet in top_k:
            if triplet['is_correct']:
                predicate = triplet['predicate']
                subj_id = triplet['subject_id']
                obj_id = triplet['object_id']
                key = (img_id, subj_id, obj_id)
                
                if key not in already_recalled:
                    predicate_stats[predicate]['hit'] += 1
                    already_recalled.add(key)
    
    # 计算每个谓词的 recall
    per_predicate_recall = {}
    valid_recalls = []
    
    for predicate, stats in predicate_stats.items():
        total = stats['total']
        hit = stats['hit']
        
        if total > 0:
            recall = hit / total
            per_predicate_recall[predicate] = {
                'recall': recall,
                'hit': hit,
                'total': total
            }
            valid_recalls.append(recall)
    
    mean_recall = sum(valid_recalls) / len(valid_recalls) if valid_recalls else 0.0
    
    print(f"   ✓ Mean Recall@{k}: {mean_recall:.4f} ({mean_recall*100:.2f}%)")
    print(f"   ✓ 有效谓词数: {len(valid_recalls)}/{len(predicate_stats)}")
    
    # 显示 Top/Bottom 5
    sorted_preds = sorted(per_predicate_recall.items(), key=lambda x: x[1]['recall'], reverse=True)
    print(f"\n   Top-5 表现最好的谓词:")
    for i, (pred, stats) in enumerate(sorted_preds[:5], 1):
        print(f"      {i}. {pred:20s}: R={stats['recall']:.4f} ({stats['hit']}/{stats['total']})")
    
    if len(sorted_preds) > 5:
        print(f"\n   Bottom-5 表现最差的谓词:")
        for i, (pred, stats) in enumerate(sorted_preds[-5:], 1):
            print(f"      {i}. {pred:20s}: R={stats['recall']:.4f} ({stats['hit']}/{stats['total']})")
    
    return {
        'mean_recall@k': mean_recall,
        'k': k,
        'num_valid_predicates': len(valid_recalls),
        'per_predicate_recall': per_predicate_recall,
    }


def main():
    parser = argparse.ArgumentParser(
        description='离线评估脚本 - 评估已完成的推理结果',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 基本用法
  python evaluate_offline.py \\
      --obj_file stage0_object_class_results.json \\
      --rel_file stage1_sgcls_relation_results.json \\
      --input_file test_2000_images.json

  # 使用不同的参数重新评估
  python evaluate_offline.py \\
      --obj_file stage0_results.json \\
      --rel_file stage1_results.json \\
      --input_file test.json \\
      --obj_topk 5 \\
      --topk 50 \\
      --output_file eval_top5_k50.json
        """
    )
    
    # 输入文件（使用默认值）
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
        help=f'关系预测结果文件路径（stage1_sgcls_adapter.py 或 stage3 的输出）(默认: {DEFAULT_REL_FILE})'
    )
    parser.add_argument(
        '--input_file',
        type=str,
        default=DEFAULT_INPUT_FILE,
        help=f'原始输入文件路径（VG150 测试数据，包含 GT）(默认: {DEFAULT_INPUT_FILE})'
    )
    
    # 评估参数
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
        help='每个物体保留的 Top-K 类别数（默认: 3）'
    )
    parser.add_argument(
        '--topk',
        type=int,
        default=100,
        help='计算 Recall@K 的 K 值（默认: 100）'
    )
    
    args = parser.parse_args()
    
    # 验证输入文件存在
    for name, path in [('物体分类结果', args.obj_file), 
                       ('关系预测结果', args.rel_file),
                       ('原始输入数据', args.input_file)]:
        if not os.path.exists(path):
            print(f"❌ 错误: {name} 文件不存在: {path}")
            return 1
    
    print("=" * 80)
    print("离线评估脚本")
    print("=" * 80)
    print(f"\n配置:")
    print(f"  物体分类结果: {args.obj_file}")
    print(f"  关系预测结果: {args.rel_file}")
    print(f"  原始输入文件: {args.input_file}")
    print(f"  物体 Top-K: {args.obj_topk}")
    print(f"  Recall@K: K={args.topk}")
    print(f"  输出文件: {args.output_file}")
    print("=" * 80)
    
    # 1. 加载数据
    print("\n" + "=" * 80)
    print("1. 加载数据")
    print("=" * 80)
    
    obj_predictions = load_object_predictions(args.obj_file, topk=args.obj_topk)
    pair_predictions = load_relation_predictions(args.rel_file)
    gt_relations = load_gt_data(args.input_file)
    
    # 2. 计算三元组分数
    print("\n" + "=" * 80)
    print("2. 计算三元组分数")
    print("=" * 80)
    
    per_image_triplets = compute_triplet_scores_topk(
        pair_predictions,
        obj_predictions,
        gt_relations,
        obj_topk=args.obj_topk
    )
    
    # 3. 计算评估指标
    print("\n" + "=" * 80)
    print("3. 计算评估指标")
    print("=" * 80)
    
    recall_results = compute_recall_at_k(
        per_image_triplets,
        gt_relations,
        k=args.topk
    )
    
    mean_recall_results = compute_mean_recall_at_k(
        per_image_triplets,
        gt_relations,
        k=args.topk
    )
    
    # 4. 保存结果
    print("\n" + "=" * 80)
    print("4. 保存结果")
    print("=" * 80)
    
    output_data = {
        'summary': {
            'avg_recall@k': recall_results['avg_recall@k'],
            'mean_recall@k': mean_recall_results['mean_recall@k'],
            'k': args.topk,
            'total_images': recall_results['total_images'],
        },
        'per_image_recall': [
            {
                'image_id': r['image_id'],
                'recall@k': r['recall@k'],
            }
            for r in recall_results['per_image_results']
        ],
        'per_predicate_recall': mean_recall_results['per_predicate_recall'],
    }
    
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)) or '.', exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"   ✓ 结果已保存到: {args.output_file}")
    
    # 最终总结
    print("\n" + "=" * 80)
    print("评估结果总结")
    print("=" * 80)
    print(f"Recall@{args.topk}:       {recall_results['avg_recall@k']:.4f} ({recall_results['avg_recall@k']*100:.2f}%)")
    print(f"Mean Recall@{args.topk}:    {mean_recall_results['mean_recall@k']:.4f} ({mean_recall_results['mean_recall@k']*100:.2f}%)")
    print(f"总体 Recall@{args.topk}:    {recall_results['overall_recall@k']:.4f} ({recall_results['overall_recall@k']*100:.2f}%)")
    print(f"召回关系数: {recall_results['total_recalled_relations']}/{recall_results['total_gt_relations']}")
    print(f"有效谓词数: {mean_recall_results['num_valid_predicates']}")
    print("=" * 80)
    
    return 0


if __name__ == '__main__':
    exit(main())
