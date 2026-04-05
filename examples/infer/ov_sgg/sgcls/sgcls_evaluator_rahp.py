"""
SGCLS 评估器 (RAHP 对齐版)

完全对齐 RAHP 的 SGCLS 评估策略：
- 每个物体只取 Top-1 预测类别（对应 RAHP 检测器的 argmax 分类）
- obj_score = 1（对应 RAHP 的 result.get_field("scores")[:] = 1）
- triple_score = rel_score（排序纯看关系分数，无物体分数干扰）
- 每个 pair 恰好 50 个候选（每个谓词一个，无组合爆炸）
- GC / NoGC / R@K / mR@K 评估流程与 RAHP sgg_eval.py 一致
"""

import json
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple, Any
import os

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

NUM_PREDICATES = len(PREDICATE_CATEGORY_MAPPING)  # 50

DATASET_DIR = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150"
OUTPUT_BASE_DIR = "/public/home/xiaojw2025/Data/sgcls_results"

DEFAULT_INPUT_FILE = f"{DATASET_DIR}/test_2000_images.json"
DEFAULT_OBJ_FILE = f"{OUTPUT_BASE_DIR}/stage0_object_class_results.json"
DEFAULT_REL_FILE = f"{OUTPUT_BASE_DIR}/stage3_final_relation_results_15_nomentionobject_v2_grpo.json"
DEFAULT_OUTPUT_FILE = f"{OUTPUT_BASE_DIR}/evaluation_results_rahp.json"


# ==================== 数据加载 ====================

def load_json(path: str) -> Any:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_gt_data(input_file: str) -> Dict[str, List[Dict]]:
    """
    加载 GT 数据，为每条 relation 补充 subject_class / object_class。
    """
    print(f"[数据] 加载 GT: {input_file}")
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

    print(f"       {len(gt_relations)} 张图片")
    return gt_relations


def load_object_predictions_top1(obj_result_file: str) -> Dict[str, str]:
    """
    加载物体分类结果，每个物体只取 Top-1 类别（对齐 RAHP 的 argmax 分类）。
    Score 不保留（RAHP 策略：所有 obj_score = 1）。

    Returns:
        {image_id_obj_id: class_name}
    """
    print(f"[数据] 加载物体分类 (Top-1): {obj_result_file}")
    obj_data = load_json(obj_result_file)

    obj_top1 = {}
    for pred in obj_data.get('predictions', []):
        image_id = pred.get('image_id')
        obj_id = pred.get('obj_id')
        if obj_id is None:
            continue
        key = str(obj_id) if (isinstance(obj_id, str) and '_' in str(obj_id)) else f"{image_id}_{obj_id}"

        score_dict = pred.get('score_dict', {})
        if not score_dict:
            continue

        best_class = max(score_dict, key=score_dict.get)
        obj_top1[key] = best_class

    print(f"       {len(obj_top1)} 个物体")
    return obj_top1


def load_relation_predictions(rel_result_file: str) -> Dict[Tuple[str, str, str], List[Dict]]:
    """
    加载关系预测结果：每个 (img_id, subj_id, obj_id) pair 的 50 个谓词及其分数。
    """
    print(f"[数据] 加载关系预测: {rel_result_file}")
    rel_data = load_json(rel_result_file)

    if 'per_image_all_candidates' in rel_data:
        candidates_dict = rel_data['per_image_all_candidates']
    elif 'per_image_candidates' in rel_data:
        candidates_dict = rel_data['per_image_candidates']
    else:
        raise ValueError(f"无法识别的关系预测结果格式: {rel_result_file}")

    pair_predictions = defaultdict(list)
    for image_id, candidates in candidates_dict.items():
        pair_groups = defaultdict(list)
        for cand in candidates:
            subj_id = str(cand.get('subject_id', ''))
            obj_id = str(cand.get('object_id', ''))
            if not subj_id or not obj_id:
                continue
            pair_key = (str(image_id), subj_id, obj_id)
            pair_groups[pair_key].append({
                'predicate': cand.get('predicted_predicate', ''),
                'similarity': cand.get('similarity', 0.0),
            })
        for pair_key, preds in pair_groups.items():
            pair_predictions[pair_key] = preds

    print(f"       {len(pair_predictions)} 个 pair")
    return dict(pair_predictions)


# ==================== RAHP 式三元组生成 ====================

def build_triplets_rahp_style(
    pair_predictions: Dict,
    obj_top1: Dict[str, str],
    gt_relations: Dict[str, List[Dict]],
) -> Dict[str, List[Dict]]:
    """
    对齐 RAHP 的 SGCLS 三元组生成策略：
    - 每个物体只有 1 个类别（top-1），score = 1
    - triple_score = rel_score（等价于 RAHP 的 obj_scores=1 → overall = rel_scores）
    - 每个 pair 恰好产生 N_predicates 个候选（通常 50）
    """
    print(f"\n[生成] RAHP 策略: top-1 类别, obj_score=1, triple_score=rel_score")

    # GT 查找表：(img_id, subj_id, obj_id, subj_class, predicate, obj_class)
    gt_lookup = set()
    for img_id, relations in gt_relations.items():
        for rel in relations:
            subj_id = str(rel.get('subject_id', ''))
            obj_id = str(rel.get('object_id', ''))
            key = (str(img_id), subj_id, obj_id,
                   rel.get('subject_class', ''), rel.get('predicate', ''), rel.get('object_class', ''))
            gt_lookup.add(key)

    per_image_triplets = defaultdict(list)
    total = 0
    skipped_no_obj = 0

    for (img_id, subj_id, obj_id), rel_preds in pair_predictions.items():
        subj_cls = obj_top1.get(f"{img_id}_{subj_id}", obj_top1.get(subj_id))
        obj_cls = obj_top1.get(f"{img_id}_{obj_id}", obj_top1.get(obj_id))

        if subj_cls is None or obj_cls is None:
            skipped_no_obj += 1
            continue

        for rel_pred in rel_preds:
            predicate = rel_pred['predicate']
            rel_score = rel_pred['similarity']

            gt_key = (img_id, subj_id, obj_id, subj_cls, predicate, obj_cls)
            is_correct = gt_key in gt_lookup

            per_image_triplets[img_id].append({
                'image_id': img_id,
                'subject_id': subj_id,
                'object_id': obj_id,
                'subject_class': subj_cls,
                'object_class': obj_cls,
                'predicate': predicate,
                'triple_score': rel_score,
                'is_correct': is_correct,
            })
            total += 1

    n_images = len(per_image_triplets)
    avg_per_image = total / n_images if n_images else 0
    avg_per_pair = total / len(pair_predictions) if pair_predictions else 0

    print(f"       总候选: {total}, 覆盖 {n_images} 张图")
    print(f"       平均每图: {avg_per_image:.0f}, 平均每 pair: {avg_per_pair:.1f}")
    if skipped_no_obj:
        print(f"       跳过 {skipped_no_obj} 个 pair (缺少物体分类)")

    return dict(per_image_triplets)


# ==================== Graph Constraint ====================

def apply_graph_constraint(per_image_triplets: Dict[str, List[Dict]]) -> Dict[str, List[Dict]]:
    """
    GC: 每个 (subj_id, obj_id) pair 只保留 triple_score 最高的一个三元组。
    等价于 RAHP 的 SGRecall（每 pair 取 argmax predicate）。
    """
    gc = {}
    for img_id, triplets in per_image_triplets.items():
        sorted_t = sorted(triplets, key=lambda x: x['triple_score'], reverse=True)
        seen = set()
        filtered = []
        for t in sorted_t:
            pair_key = (t['subject_id'], t['object_id'])
            if pair_key not in seen:
                seen.add(pair_key)
                filtered.append(t)
        gc[img_id] = filtered
    return gc


# ==================== 评估指标 ====================

def compute_recall_at_k(
    per_image_triplets: Dict[str, List[Dict]],
    gt_relations: Dict[str, List[Dict]],
    k: int = 100,
) -> Dict[str, Any]:
    """
    R@K：每张图取 top-K → 计算召回率 → 所有图取平均。
    遍历 gt_relations 确保无预测的图片也计入（recall=0）。
    """
    total_recalled = 0
    total_gt = 0
    total_recalled_base = 0
    total_gt_base = 0
    total_recalled_novel = 0
    total_gt_novel = 0
    image_recalls = []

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

        if not gt_set:
            continue

        triplets = per_image_triplets.get(img_id, [])
        top_k = sorted(triplets, key=lambda x: x['triple_score'], reverse=True)[:k]

        recalled = set()
        recalled_base = set()
        recalled_novel = set()
        for t in top_k:
            if t['is_correct']:
                gt_key = (t['subject_id'], t['object_id'], t['predicate'])
                recalled.add(gt_key)
                cat = PREDICATE_CATEGORY_MAPPING.get(t['predicate'], 'base')
                if cat == 'base':
                    recalled_base.add(gt_key)
                else:
                    recalled_novel.add(gt_key)

        n_gt = len(gt_set)
        image_recalls.append(len(recalled) / n_gt)
        total_recalled += len(recalled)
        total_gt += n_gt
        total_recalled_base += len(recalled_base)
        total_gt_base += len(gt_set_base)
        total_recalled_novel += len(recalled_novel)
        total_gt_novel += len(gt_set_novel)

    avg_recall = sum(image_recalls) / len(image_recalls) if image_recalls else 0
    overall_recall = total_recalled / total_gt if total_gt else 0
    overall_base = total_recalled_base / total_gt_base if total_gt_base else 0
    overall_novel = total_recalled_novel / total_gt_novel if total_gt_novel else 0

    return {
        'avg_recall': avg_recall,
        'overall_recall': overall_recall,
        'overall_recall_base': overall_base,
        'overall_recall_novel': overall_novel,
        'recalled': total_recalled,
        'gt': total_gt,
        'recalled_base': total_recalled_base,
        'gt_base': total_gt_base,
        'recalled_novel': total_recalled_novel,
        'gt_novel': total_gt_novel,
        'n_images': len(image_recalls),
    }


def compute_mean_recall_at_k(
    per_image_triplets: Dict[str, List[Dict]],
    gt_relations: Dict[str, List[Dict]],
    k: int = 100,
) -> Dict[str, Any]:
    """
    mR@K（对齐 RAHP SGMeanRecall）：
    1. 每张图每个谓词：recall_hit / recall_count → 追加到该谓词的列表
    2. 每个谓词：对列表取 mean（跨图平均）
    3. mR = 所有谓词平均 / NUM_PREDICATES（50）
    """
    # 构建 GT 索引：img → predicate → set((subj_id, obj_id, predicate))
    gt_by_image = {}
    for img_id, gt_rels in gt_relations.items():
        pred_map = defaultdict(set)
        for rel in gt_rels:
            predicate = rel.get('predicate', '')
            if not predicate:
                continue
            key = (str(rel.get('subject_id', '')), str(rel.get('object_id', '')), predicate)
            pred_map[predicate].add(key)
        if pred_map:
            gt_by_image[img_id] = pred_map

    predicate_recalls = {p: [] for p in PREDICATE_CATEGORY_MAPPING}

    for img_id, gt_pred_map in gt_by_image.items():
        triplets = per_image_triplets.get(img_id, [])
        top_k = sorted(triplets, key=lambda x: x['triple_score'], reverse=True)[:k]

        recalled_by_pred = defaultdict(set)
        for t in top_k:
            if t.get('is_correct', False):
                pred = t['predicate']
                key = (t['subject_id'], t['object_id'], pred)
                if key in gt_pred_map.get(pred, set()):
                    recalled_by_pred[pred].add(key)

        for predicate, gt_set in gt_pred_map.items():
            hit = len(recalled_by_pred.get(predicate, set()))
            predicate_recalls[predicate].append(hit / len(gt_set))

    all_predicate_names = sorted(PREDICATE_CATEGORY_MAPPING.keys())
    per_pred = {}
    sum_all = 0.0
    sum_base = 0.0
    sum_novel = 0.0
    n_base = 0
    n_novel = 0

    for pred in all_predicate_names:
        recalls = predicate_recalls[pred]
        avg_r = sum(recalls) / len(recalls) if recalls else 0.0
        cat = PREDICATE_CATEGORY_MAPPING[pred]
        per_pred[pred] = {'recall': avg_r, 'n_images': len(recalls), 'category': cat}
        sum_all += avg_r
        if cat == 'base':
            sum_base += avg_r
            n_base += 1
        else:
            sum_novel += avg_r
            n_novel += 1

    mr = sum_all / NUM_PREDICATES
    mr_base = sum_base / n_base if n_base else 0
    mr_novel = sum_novel / n_novel if n_novel else 0

    return {
        'mean_recall': mr,
        'mean_recall_base': mr_base,
        'mean_recall_novel': mr_novel,
        'per_predicate': per_pred,
    }


def compute_oracle_recall(
    per_image_triplets: Dict[str, List[Dict]],
    gt_relations: Dict[str, List[Dict]],
) -> Dict[str, Any]:
    """Oracle Recall：不限 K，候选池中存在正确三元组即算命中。"""
    total_gt = 0
    total_hit = 0
    total_gt_base = 0
    total_hit_base = 0
    total_gt_novel = 0
    total_hit_novel = 0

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

        correct = set()
        correct_base = set()
        correct_novel = set()
        for t in per_image_triplets.get(img_id, []):
            if t['is_correct']:
                key = (t['subject_id'], t['object_id'], t['predicate'])
                correct.add(key)
                cat = PREDICATE_CATEGORY_MAPPING.get(t['predicate'], 'base')
                if cat == 'base':
                    correct_base.add(key)
                else:
                    correct_novel.add(key)

        total_gt += len(gt_set)
        total_hit += len(gt_set & correct)
        total_gt_base += len(gt_set_base)
        total_hit_base += len(gt_set_base & correct_base)
        total_gt_novel += len(gt_set_novel)
        total_hit_novel += len(gt_set_novel & correct_novel)

    oracle = total_hit / total_gt if total_gt else 0
    oracle_base = total_hit_base / total_gt_base if total_gt_base else 0
    oracle_novel = total_hit_novel / total_gt_novel if total_gt_novel else 0

    return {
        'oracle': oracle,
        'oracle_base': oracle_base,
        'oracle_novel': oracle_novel,
        'hit': total_hit,
        'gt': total_gt,
    }


# ==================== 物体分类准确率诊断 ====================

def compute_obj_classification_accuracy(
    obj_top1: Dict[str, str],
    gt_relations: Dict[str, List[Dict]],
    input_file: str,
) -> Dict[str, Any]:
    """
    诊断物体分类准确率：对比 top-1 预测与 GT 类别。
    这是 SGCLS 任务的关键瓶颈指标。
    """
    data = load_json(input_file)
    total = 0
    correct = 0

    for img_data in data:
        image_id = str(img_data['image_id'])
        for obj in img_data.get('objects', []):
            obj_id = str(obj.get('id', ''))
            gt_class = obj.get('class_name', '')
            if not gt_class:
                continue
            key = f"{image_id}_{obj_id}"
            pred_class = obj_top1.get(key)
            if pred_class is None:
                continue
            total += 1
            if pred_class == gt_class:
                correct += 1

    acc = correct / total if total else 0
    return {'accuracy': acc, 'correct': correct, 'total': total}


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(description='SGCLS 评估器 (RAHP 对齐版)')
    parser.add_argument('--obj_file', type=str, default=DEFAULT_OBJ_FILE,
                        help='物体分类结果文件')
    parser.add_argument('--rel_file', type=str, default=DEFAULT_REL_FILE,
                        help='关系预测结果文件')
    parser.add_argument('--input_file', type=str, default=DEFAULT_INPUT_FILE,
                        help='GT 数据文件 (VG150 test)')
    parser.add_argument('--output_file', type=str, default=DEFAULT_OUTPUT_FILE,
                        help='输出结果文件')
    parser.add_argument('--k_values', type=int, nargs='+', default=[20, 50, 100],
                        help='R@K / mR@K 的 K 值列表')

    args = parser.parse_args()
    k_values = sorted(set(args.k_values))

    print("=" * 70)
    print("SGCLS 评估器 (RAHP 对齐版)")
    print("=" * 70)
    print(f"  策略: top-1 物体类别, obj_score=1, triple_score=rel_score")
    print(f"  物体分类: {args.obj_file}")
    print(f"  关系预测: {args.rel_file}")
    print(f"  GT 数据:  {args.input_file}")
    print(f"  K 值:     {k_values}")
    print("=" * 70)

    # 1. 加载数据
    gt_relations = load_gt_data(args.input_file)
    obj_top1 = load_object_predictions_top1(args.obj_file)
    pair_predictions = load_relation_predictions(args.rel_file)

    # 2. 物体分类准确率诊断
    print("\n" + "-" * 70)
    print("[诊断] 物体分类准确率 (Top-1)")
    print("-" * 70)
    obj_acc = compute_obj_classification_accuracy(obj_top1, gt_relations, args.input_file)
    print(f"  准确率: {obj_acc['accuracy']:.4f} ({obj_acc['accuracy']*100:.2f}%)")
    print(f"  正确/总数: {obj_acc['correct']}/{obj_acc['total']}")
    print(f"  (此指标直接决定 SGCLS 召回上限，RAHP 的训练检测器此值远高于零样本 VLM)")

    # 3. 生成三元组 (RAHP 策略)
    per_image_triplets = build_triplets_rahp_style(pair_predictions, obj_top1, gt_relations)

    # 4. Oracle Recall
    print("\n" + "-" * 70)
    print("[诊断] Oracle Recall")
    print("-" * 70)
    oracle = compute_oracle_recall(per_image_triplets, gt_relations)
    print(f"  [All]   {oracle['oracle']*100:.2f}%  ({oracle['hit']}/{oracle['gt']})")
    print(f"  [Base]  {oracle['oracle_base']*100:.2f}%")
    print(f"  [Novel] {oracle['oracle_novel']*100:.2f}%")

    # 5. GC + NoGC 评估
    gc_triplets = apply_graph_constraint(per_image_triplets)

    print("\n" + "=" * 70)
    print("评估结果")
    print("=" * 70)

    all_results = {}
    for mode_name, mode_triplets in [('gc', gc_triplets), ('nogc', per_image_triplets)]:
        mode_label = "Graph Constraint (R@K / mR@K)" if mode_name == 'gc' \
            else "No Graph Constraint (ng-R@K / ng-mR@K)"
        prefix = "R" if mode_name == 'gc' else "ng-R"
        mprefix = "mR" if mode_name == 'gc' else "ng-mR"

        print(f"\n  >>> {mode_label}")

        mode_results = {}
        for k in k_values:
            rk = compute_recall_at_k(mode_triplets, gt_relations, k=k)
            mk = compute_mean_recall_at_k(mode_triplets, gt_relations, k=k)

            print(f"    {prefix}@{k}:  [All] {rk['avg_recall']*100:.2f}%"
                  f"  [Base] {rk['overall_recall_base']*100:.2f}%"
                  f"  [Novel] {rk['overall_recall_novel']*100:.2f}%"
                  f"  (召回 {rk['recalled']}/{rk['gt']})")
            print(f"    {mprefix}@{k}: [All] {mk['mean_recall']*100:.2f}%"
                  f"  [Base] {mk['mean_recall_base']*100:.2f}%"
                  f"  [Novel] {mk['mean_recall_novel']*100:.2f}%")

            mode_results[k] = {
                'recall': rk,
                'mean_recall': mk,
            }
        all_results[mode_name] = mode_results

    # 6. 打印 Top/Bottom 谓词 (NoGC R@100)
    mk100 = all_results.get('nogc', {}).get(100, {}).get('mean_recall', {})
    per_pred = mk100.get('per_predicate', {})
    if per_pred:
        sorted_preds = sorted(per_pred.items(), key=lambda x: x[1]['recall'], reverse=True)
        print(f"\n  Top-5 谓词 (ng-mR@100):")
        for i, (p, s) in enumerate(sorted_preds[:5], 1):
            print(f"    {i}. {p:20s} [{s['category']:5s}] {s['recall']*100:.2f}%  ({s['n_images']} 图)")
        print(f"  Bottom-5 谓词:")
        for i, (p, s) in enumerate(sorted_preds[-5:], 1):
            print(f"    {i}. {p:20s} [{s['category']:5s}] {s['recall']*100:.2f}%  ({s['n_images']} 图)")

    # 7. 保存结果
    summary = {
        'strategy': 'RAHP-aligned: top1_obj, score=1, triple_score=rel_score',
        'k_values': k_values,
        'obj_classification_accuracy': obj_acc,
        'oracle_recall': oracle,
        'metrics': {},
    }
    for mode_name in ['gc', 'nogc']:
        mode_metrics = {}
        for k, res in all_results[mode_name].items():
            rk = res['recall']
            mk = res['mean_recall']
            mode_metrics[f'@{k}'] = {
                'avg_recall': rk['avg_recall'],
                'overall_recall': rk['overall_recall'],
                'overall_recall_base': rk['overall_recall_base'],
                'overall_recall_novel': rk['overall_recall_novel'],
                'recalled': rk['recalled'],
                'gt': rk['gt'],
                'mean_recall': mk['mean_recall'],
                'mean_recall_base': mk['mean_recall_base'],
                'mean_recall_novel': mk['mean_recall_novel'],
            }
        summary['metrics'][mode_name] = mode_metrics

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)) or '.', exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n  结果已保存: {args.output_file}")
    print("=" * 70)


if __name__ == '__main__':
    main()
