#!/usr/bin/env python3
"""
谓词混淆矩阵分析：对于每个 GT 谓词，统计模型预测成了哪些谓词。
仅分析 GT pair 在候选中且排名 <=50 但预测错误的情况（最大瓶颈）。
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_stage3_ovsgg as ev

DEFAULT_STAGE3_FILE = ev.DEFAULT_STAGE3_FILE
DEFAULT_GT_FILE = ev.DEFAULT_GT_FILE


def build_confusion(stage3_path: str, gt_path: str, rank_cutoff: int = 50):
    with open(stage3_path, "r") as f:
        stage3 = json.load(f)
    per_image_raw = ev.normalize_per_image_map(ev.get_per_image_candidate_lists(stage3))
    per_image_collapsed = {
        iid: ev.collapse_per_pair_top1(cands, exclude_no_relation=True)
        for iid, cands in per_image_raw.items()
    }
    gt_edges_by_image, gt_obj_map, id_to_box_by_image = ev.load_gt_from_test_json(gt_path)

    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    gt_total: Dict[str, int] = defaultdict(int)
    gt_correct: Dict[str, int] = defaultdict(int)

    for image_id, gt_edges in gt_edges_by_image.items():
        collapsed = per_image_collapsed.get(image_id, [])
        sorted_preds = sorted(collapsed, key=lambda x: float(x.get("similarity", 0.0)), reverse=True)

        pair_to_rank_pred = {}
        for rank_idx, pred in enumerate(sorted_preds):
            sid = ev._norm_id(pred.get("subject_id"))
            oid = ev._norm_id(pred.get("object_id"))
            pk = (sid, oid)
            if pk not in pair_to_rank_pred:
                pair_to_rank_pred[pk] = (rank_idx + 1, pred)

        for edge in gt_edges:
            gt_pred = edge["pred_n"]
            pk = (edge["sid"], edge["oid"])
            gt_total[gt_pred] += 1

            if pk not in pair_to_rank_pred:
                continue
            rank, pred_info = pair_to_rank_pred[pk]
            predicted = ev._norm_predicate_label(
                pred_info.get("predicted_predicate") or pred_info.get("predicate")
            )
            if predicted == gt_pred:
                gt_correct[gt_pred] += 1
            else:
                confusion[gt_pred][predicted] += 1

    print("=" * 100)
    print(f"谓词混淆矩阵（所有排名，不限 top-K）")
    print("=" * 100)

    sorted_gt_preds = sorted(gt_total.keys(), key=lambda p: -gt_total[p])

    for gt_pred in sorted_gt_preds:
        total = gt_total[gt_pred]
        correct = gt_correct.get(gt_pred, 0)
        wrong_total = total - correct
        acc = correct / total * 100 if total else 0

        if wrong_total == 0:
            continue

        confusions = confusion[gt_pred]
        top_confusions = sorted(confusions.items(), key=lambda x: -x[1])[:8]

        print(f"\n  GT: {gt_pred:<20} (总计 {total}, 正确 {correct}, 准确率 {acc:.1f}%)")
        print(f"    被误判为:")
        for pred_name, cnt in top_confusions:
            pct = cnt / wrong_total * 100
            bar = "#" * int(pct / 2)
            print(f"      -> {pred_name:<20} {cnt:>5} ({pct:>5.1f}% of errors) {bar}")

    print("\n\n" + "=" * 100)
    print("最严重的混淆对（双向）")
    print("=" * 100)

    bidirectional: Dict[Tuple[str, str], int] = defaultdict(int)
    for gt_pred, confusions in confusion.items():
        for pred_name, cnt in confusions.items():
            pair = tuple(sorted([gt_pred, pred_name]))
            bidirectional[pair] += cnt

    sorted_pairs = sorted(bidirectional.items(), key=lambda x: -x[1])[:30]
    print(f"\n  {'谓词 A':<20} {'谓词 B':<20} {'总混淆次数':>10}  方向分解")
    print(f"  {'-'*20} {'-'*20} {'-'*10}  {'-'*40}")
    for (a, b), total in sorted_pairs:
        a_to_b = confusion[a].get(b, 0)
        b_to_a = confusion[b].get(a, 0)
        print(f"  {a:<20} {b:<20} {total:>10}  {a}->{b}: {a_to_b}, {b}->{a}: {b_to_a}")

    print("\n\n" + "=" * 100)
    print("准确率最低的谓词（GT>=20 的）")
    print("=" * 100)
    low_acc = [(p, gt_correct.get(p, 0) / gt_total[p] * 100, gt_total[p])
               for p in sorted_gt_preds if gt_total[p] >= 20]
    low_acc.sort(key=lambda x: x[1])
    print(f"\n  {'谓词':<22} {'准确率':>8} {'GT总数':>8} {'正确数':>8}")
    for pred, acc, total in low_acc[:25]:
        correct = gt_correct.get(pred, 0)
        print(f"  {pred:<22} {acc:>7.1f}% {total:>8} {correct:>8}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage3_file", default=DEFAULT_STAGE3_FILE)
    parser.add_argument("--gt_file", default=DEFAULT_GT_FILE)
    args = parser.parse_args()
    build_confusion(args.stage3_file, args.gt_file)


if __name__ == "__main__":
    main()
