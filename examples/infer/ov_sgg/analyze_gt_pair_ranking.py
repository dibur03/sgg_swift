#!/usr/bin/env python3
"""
分析 GT pair 在全局排序中的位置：
- 有多少 GT 关系对应的 pair 排在 top-K 之外？
- GT pair 的排名分布如何？
- 是"预测谓词错了但 pair 排名靠前"还是"pair 排名本身就低"？
"""

from __future__ import annotations
import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_stage3_ovsgg as ev

STAGE3_DATA_DIR = "/public/home/xiaojw2025/Data/stage3"
DEFAULT_STAGE3_FILE = ev.DEFAULT_STAGE3_FILE
DEFAULT_GT_FILE = ev.DEFAULT_GT_FILE


def analyze_gt_pair_ranking(
    stage3_path: str,
    gt_path: str,
    k_list: List[int] = [50, 100],
    iou_thres: float = 0.5,
):
    with open(stage3_path, "r", encoding="utf-8") as f:
        stage3 = json.load(f)

    per_image_raw = ev.normalize_per_image_map(ev.get_per_image_candidate_lists(stage3))

    per_image_collapsed: Dict[Any, List[Dict[str, Any]]] = {}
    for iid, cands in per_image_raw.items():
        per_image_collapsed[iid] = ev.collapse_per_pair_top1(cands, exclude_no_relation=True)

    gt_edges_by_image, gt_obj_map, id_to_box_by_image = ev.load_gt_from_test_json(gt_path)

    total_gt_edges = 0
    gt_pair_found_in_candidates = 0
    gt_pair_not_found = 0
    gt_pair_pred_correct_count = 0
    gt_pair_pred_wrong_count = 0

    gt_pair_ranks: List[int] = []
    gt_pair_correct_ranks: List[int] = []
    gt_pair_wrong_ranks: List[int] = []
    gt_pair_similarities: List[float] = []

    outside_topk_counts = {k: 0 for k in k_list}
    outside_topk_correct_pred = {k: 0 for k in k_list}
    outside_topk_wrong_pred = {k: 0 for k in k_list}

    per_predicate_stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"total_gt": 0, "pair_found": 0, "pred_correct": 0, "outside_50": 0, "outside_100": 0}
    )

    per_image_details: List[Dict[str, Any]] = []

    for image_id in gt_edges_by_image:
        gt_edges = gt_edges_by_image[image_id]
        collapsed = per_image_collapsed.get(image_id, [])
        obj_map = gt_obj_map.get(image_id, {})
        id_to_box = id_to_box_by_image.get(image_id, {})

        sorted_preds = sorted(collapsed, key=lambda x: float(x.get("similarity", 0.0)), reverse=True)

        pair_to_rank = {}
        pair_to_pred_info = {}
        for rank_idx, pred in enumerate(sorted_preds):
            sid = ev._norm_id(pred.get("subject_id"))
            oid = ev._norm_id(pred.get("object_id"))
            pk = (sid, oid)
            if pk not in pair_to_rank:
                pair_to_rank[pk] = rank_idx + 1
                pair_to_pred_info[pk] = pred

        n_collapsed = len(sorted_preds)
        img_gt_count = len(gt_edges)
        img_found = 0
        img_correct = 0
        img_outside_50 = 0
        img_outside_100 = 0

        for edge in gt_edges:
            total_gt_edges += 1
            gt_pred = edge["pred_n"]
            gs = edge["sid"]
            go = edge["oid"]
            pk = (gs, go)

            per_predicate_stats[gt_pred]["total_gt"] += 1

            if pk in pair_to_rank:
                gt_pair_found_in_candidates += 1
                img_found += 1
                rank = pair_to_rank[pk]
                pred_info = pair_to_pred_info[pk]
                pred_predicate = ev._norm_predicate_label(
                    pred_info.get("predicted_predicate") or pred_info.get("predicate")
                )
                sim = float(pred_info.get("similarity", 0.0))

                gt_pair_ranks.append(rank)
                gt_pair_similarities.append(sim)
                per_predicate_stats[gt_pred]["pair_found"] += 1

                is_correct = (pred_predicate == gt_pred)
                if is_correct:
                    gt_pair_pred_correct_count += 1
                    gt_pair_correct_ranks.append(rank)
                    img_correct += 1
                    per_predicate_stats[gt_pred]["pred_correct"] += 1
                else:
                    gt_pair_pred_wrong_count += 1
                    gt_pair_wrong_ranks.append(rank)

                for k in k_list:
                    if rank > k:
                        outside_topk_counts[k] += 1
                        if is_correct:
                            outside_topk_correct_pred[k] += 1
                        else:
                            outside_topk_wrong_pred[k] += 1
                if rank > 50:
                    per_predicate_stats[gt_pred]["outside_50"] += 1
                    img_outside_50 += 1
                if rank > 100:
                    per_predicate_stats[gt_pred]["outside_100"] += 1
                    img_outside_100 += 1
            else:
                gt_pair_not_found += 1

        per_image_details.append({
            "image_id": image_id,
            "n_gt": img_gt_count,
            "n_collapsed_pairs": n_collapsed,
            "gt_pairs_found": img_found,
            "gt_pred_correct": img_correct,
            "gt_outside_top50": img_outside_50,
            "gt_outside_top100": img_outside_100,
        })

    print("=" * 90)
    print("GT Pair 排名分析")
    print("=" * 90)
    print(f"Stage3 文件: {stage3_path}")
    print(f"GT 文件: {gt_path}")
    print()

    print("【1. 总体统计】")
    print(f"  GT 关系总数: {total_gt_edges}")
    print(f"  GT pair 在候选中找到: {gt_pair_found_in_candidates} ({gt_pair_found_in_candidates/total_gt_edges*100:.1f}%)")
    print(f"  GT pair 未在候选中: {gt_pair_not_found} ({gt_pair_not_found/total_gt_edges*100:.1f}%)")
    print()

    print("【2. 找到的 GT pair 中，谓词预测是否正确】")
    found = gt_pair_found_in_candidates
    print(f"  谓词预测正确: {gt_pair_pred_correct_count} ({gt_pair_pred_correct_count/found*100:.1f}%)")
    print(f"  谓词预测错误: {gt_pair_pred_wrong_count} ({gt_pair_pred_wrong_count/found*100:.1f}%)")
    print()

    print("【3. GT pair 排在 Top-K 之外的比例】")
    for k in k_list:
        outside = outside_topk_counts[k]
        pct = outside / found * 100 if found else 0
        print(f"  排在 Top-{k} 之外: {outside}/{found} ({pct:.1f}%)")
        correct_outside = outside_topk_correct_pred[k]
        wrong_outside = outside_topk_wrong_pred[k]
        if outside > 0:
            print(f"    其中谓词预测正确但排名不够: {correct_outside} ({correct_outside/outside*100:.1f}%)")
            print(f"    其中谓词预测本身就错: {wrong_outside} ({wrong_outside/outside*100:.1f}%)")
    print()

    print("【4. GT pair 排名分布（所有找到的 GT pair）】")
    if gt_pair_ranks:
        import numpy as np
        ranks = np.array(gt_pair_ranks)
        for pctl in [10, 25, 50, 75, 90, 95, 99]:
            print(f"  {pctl}th percentile: rank {np.percentile(ranks, pctl):.0f}")
        print(f"  均值: {ranks.mean():.1f}, 中位数: {np.median(ranks):.1f}, 最大: {ranks.max()}")

        bins = [(1, 10), (11, 20), (21, 50), (51, 100), (101, 200), (201, 500), (501, float("inf"))]
        print("\n  排名区间分布:")
        for lo, hi in bins:
            if hi == float("inf"):
                cnt = int(np.sum(ranks >= lo))
                label = f"  [{lo:>4}, +inf)"
            else:
                cnt = int(np.sum((ranks >= lo) & (ranks <= hi)))
                label = f"  [{lo:>4}, {hi:>4}]"
            bar = "#" * int(cnt / found * 100)
            print(f"  {label}: {cnt:>6} ({cnt/found*100:>5.1f}%) {bar}")
    print()

    print("【5. 谓词预测正确 vs 错误的排名分布】")
    if gt_pair_correct_ranks:
        import numpy as np
        cr = np.array(gt_pair_correct_ranks)
        wr = np.array(gt_pair_wrong_ranks) if gt_pair_wrong_ranks else np.array([0])
        print(f"  预测正确 ({len(cr)}条): 中位数 rank={np.median(cr):.0f}, 均值={cr.mean():.1f}")
        print(f"  预测错误 ({len(wr)}条): 中位数 rank={np.median(wr):.0f}, 均值={wr.mean():.1f}")
    print()

    print("【6. GT pair 的相似度分布】")
    if gt_pair_similarities:
        import numpy as np
        sims = np.array(gt_pair_similarities)
        print(f"  均值: {sims.mean():.4f}, 标准差: {sims.std():.4f}")
        print(f"  min={sims.min():.4f}, 25%={np.percentile(sims, 25):.4f}, "
              f"50%={np.median(sims):.4f}, 75%={np.percentile(sims, 75):.4f}, max={sims.max():.4f}")
    print()

    print("【7. 各图 GT 覆盖情况（前20张最差的图）】")
    worst_imgs = sorted(per_image_details, key=lambda x: x["gt_outside_top50"] / max(x["n_gt"], 1), reverse=True)
    print(f"  {'image_id':>12} {'n_gt':>5} {'n_pairs':>7} {'found':>6} {'correct':>8} {'out50':>6} {'out100':>6}")
    for d in worst_imgs[:20]:
        print(f"  {str(d['image_id']):>12} {d['n_gt']:>5} {d['n_collapsed_pairs']:>7} "
              f"{d['gt_pairs_found']:>6} {d['gt_pred_correct']:>8} {d['gt_outside_top50']:>6} {d['gt_outside_top100']:>6}")
    print()

    print("【8. 按谓词统计（GT pair 排名 & 预测准确率）】")
    print(f"  {'predicate':<22} {'gt':>5} {'found':>6} {'correct':>8} {'acc%':>6} {'out50':>6} {'out100':>6} {'out50%':>7}")
    print(f"  {'-'*22} {'-'*5} {'-'*6} {'-'*8} {'-'*6} {'-'*6} {'-'*6} {'-'*7}")
    sorted_preds = sorted(per_predicate_stats.items(), key=lambda x: -x[1]["total_gt"])
    for pred_name, st in sorted_preds:
        gt_n = st["total_gt"]
        fd = st["pair_found"]
        co = st["pred_correct"]
        o50 = st["outside_50"]
        o100 = st["outside_100"]
        acc = co / fd * 100 if fd else 0
        o50_pct = o50 / fd * 100 if fd else 0
        print(f"  {pred_name:<22} {gt_n:>5} {fd:>6} {co:>8} {acc:>5.1f}% {o50:>6} {o100:>6} {o50_pct:>6.1f}%")

    print("\n" + "=" * 90)
    print("【总结】")
    print(f"  Recall@50 的性能上界 = GT pair 谓词预测正确 且 排名 <=50 的比例")
    correct_in_top50 = sum(1 for r in gt_pair_correct_ranks if r <= 50)
    print(f"  = {correct_in_top50}/{total_gt_edges} = {correct_in_top50/total_gt_edges*100:.2f}%")
    print()
    print("  性能损失分解:")
    print(f"    (a) GT pair 不在候选中:          {gt_pair_not_found}/{total_gt_edges} ({gt_pair_not_found/total_gt_edges*100:.1f}%)")
    wrong_in_top50 = sum(1 for r in gt_pair_wrong_ranks if r <= 50)
    print(f"    (b) pair 排名 <=50 但谓词预测错: {wrong_in_top50}/{total_gt_edges} ({wrong_in_top50/total_gt_edges*100:.1f}%)")
    correct_outside_50 = sum(1 for r in gt_pair_correct_ranks if r > 50)
    print(f"    (c) 谓词预测对但排名 >50:        {correct_outside_50}/{total_gt_edges} ({correct_outside_50/total_gt_edges*100:.1f}%)")
    wrong_outside_50 = sum(1 for r in gt_pair_wrong_ranks if r > 50)
    print(f"    (d) 谓词预测错且排名 >50:        {wrong_outside_50}/{total_gt_edges} ({wrong_outside_50/total_gt_edges*100:.1f}%)")
    print()
    print("  --> (b) 高 = embedding 区分力不足（需改进训练/模板）")
    print("  --> (c) 高 = 排序/打分校准有问题（Z-score 等后处理可缓解）")
    print("  --> (d) 高 = 双重困难（既区分不了谓词，又排不上去）")
    print("=" * 90)


def main():
    parser = argparse.ArgumentParser(description="分析 GT pair 在全局排序中的位置")
    parser.add_argument("--stage3_file", default=DEFAULT_STAGE3_FILE)
    parser.add_argument("--gt_file", default=DEFAULT_GT_FILE)
    parser.add_argument("--k", type=int, nargs="+", default=[50, 100])
    args = parser.parse_args()
    analyze_gt_pair_ranking(args.stage3_file, args.gt_file, k_list=args.k)


if __name__ == "__main__":
    main()
