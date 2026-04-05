#!/usr/bin/env python3
"""
SGCLS 评测（物体 Top-1 × 关系 Top-1）

使用离线的：
- 物体分类结果 JSON（与 predict_object_class_recall.py / sgcls_evaluator 相同格式）
- 关系预测 JSON（per_image_all_candidates 或 per_image_candidates，与 Stage3 一致）

策略：
- 每个物体只保留 **Top-1** 类别（score_dict 按分排序取 1 个）
- 每个 (image, subj, obj) pair 的 50 个谓词预测中只保留 **similarity 最高** 的一条

然后 triple_score = rel_score × subj_score × obj_score，每个 pair **仅 1 个三元组候选**，
再调用 `sgcls_evaluator` 中已有的 `compute_triplet_scores_topk`（obj_topk=1）与 R@K / mR@K。

用法:
  python evaluate_sgcls_top1.py
  python evaluate_sgcls_top1.py --obj_file ... --rel_file ... --input_file ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

# 与 sgcls/sgcls_evaluator.py 中 DATASET_DIR / OUTPUT_BASE_DIR 对齐
_DATASET_DIR = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150"
_OUTPUT_BASE_DIR = "/public/home/xiaojw2025/Data/stage3"
_SGCLS_RESULTS_DIR = "/public/home/xiaojw2025/Data/sgcls_results"

DEFAULT_INPUT_FILE = f"{_DATASET_DIR}/test_5000_v2.json"
DEFAULT_OBJ_FILE = f"/public/home/xiaojw2025/Data/sgcls_results/stage0_5000_acc_object_class_results.json"
DEFAULT_REL_FILE = f"{_OUTPUT_BASE_DIR}/grpo_4b_5000_alltop1_v2.json"
DEFAULT_OUTPUT_FILE = f"{_OUTPUT_BASE_DIR}/evaluate_sgcls_top1_results.json"
DEFAULT_CO_OCCURRENCE_FILE = f"{_DATASET_DIR}/co_occurrence_matrix.json"

# 与 sgcls_evaluator 同目录
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from sgcls_evaluator import (
    apply_graph_constraint,
    apply_predicate_dedup,
    compute_mean_recall_at_k,
    compute_oracle_recall,
    compute_recall_at_k,
    compute_triplet_scores_topk,
    load_co_occurrence_matrix,
    load_gt_data,
    load_object_predictions,
    load_relation_predictions,
)


def filter_relation_top1_per_pair(
    pair_predictions: Dict[Any, List[Dict]],
) -> Dict[Any, List[Dict]]:
    """
    每个 pair 只保留 similarity 最高的谓词预测（若并列取列表中先出现的 max）。
    """
    out: Dict[Any, List[Dict]] = {}
    for pair_key, preds in pair_predictions.items():
        if not preds:
            continue
        best = max(preds, key=lambda x: float(x.get("similarity", 0.0)))
        out[pair_key] = [best]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SGCLS 评测：物体 Top-1 + 每 pair 关系 Top-1，复用 sgcls_evaluator 指标"
    )
    parser.add_argument(
        "--obj_file",
        type=str,
        default=DEFAULT_OBJ_FILE,
        help=f"物体分类 JSON，默认: {DEFAULT_OBJ_FILE}",
    )
    parser.add_argument(
        "--rel_file",
        type=str,
        default=DEFAULT_REL_FILE,
        help=f"关系预测 JSON（per_image_all_candidates），默认: {DEFAULT_REL_FILE}",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=DEFAULT_INPUT_FILE,
        help=f"VG 测试集 GT，默认: {DEFAULT_INPUT_FILE}",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=DEFAULT_OUTPUT_FILE,
        help=f"评测结果写出路径，默认: {DEFAULT_OUTPUT_FILE}；设为 none 则只打印不落盘",
    )
    parser.add_argument(
        "--k_values",
        type=int,
        nargs="+",
        default=[20, 50, 100],
    )
    parser.add_argument("--topk", type=int, default=None, help="仅算单个 K 时指定，覆盖 k_values")
    parser.add_argument("--strict_mode", action="store_true", default=True)
    parser.add_argument(
        "--co_occurrence_file",
        type=str,
        default=DEFAULT_CO_OCCURRENCE_FILE,
        help=f"共现矩阵，默认: {DEFAULT_CO_OCCURRENCE_FILE}",
    )
    parser.add_argument(
        "--co_occurrence_threshold",
        type=int,
        default=0,
        help=">0 时启用共现过滤；0 表示关闭（默认）",
    )
    parser.add_argument("--predicate_top_ratio", type=float, default=1.0)
    parser.add_argument("--obj_score_exp", type=float, default=1.0)
    parser.add_argument(
        "--rel_normalize",
        type=str,
        choices=["none", "softmax", "minmax"],
        default="none",
    )
    parser.add_argument("--softmax_temperature", type=float, default=0.1)
    args = parser.parse_args()

    out_path = (args.output_file or "").strip()
    if out_path.lower() in ("none", "null", ""):
        out_file = ""
    else:
        out_file = out_path

    effective_k_values = args.k_values
    if args.topk is not None:
        effective_k_values = [args.topk]
    effective_k_values = sorted({int(k) for k in effective_k_values if int(k) > 0})
    if not effective_k_values:
        raise ValueError("k_values 不能为空")

    print("=" * 80)
    print("SGCLS 评测 — 物体 Top-1 × 关系 Top-1")
    print("=" * 80)
    print(f"  物体结果: {args.obj_file}  (每物体仅 Top-1)")
    print(f"  关系结果: {args.rel_file}  (每 pair 仅 similarity Top-1 谓词)")
    print(f"  GT 数据:  {args.input_file}")
    print(f"  K 列表:   {effective_k_values}")
    print(f"  输出:     {out_file or '(仅终端，未写文件)'}")
    print("=" * 80)

    # 1) 物体 Top-1
    obj_predictions = load_object_predictions(args.obj_file, topk=1)

    # 2) 关系：每 pair Top-1 谓词
    pair_predictions_full = load_relation_predictions(args.rel_file)
    pair_predictions = filter_relation_top1_per_pair(pair_predictions_full)
    n_pairs_full = len(pair_predictions_full)
    n_pairs = len(pair_predictions)
    print(f"\n  关系 pair: {n_pairs_full} → Top-1 谓词后 {n_pairs}（无候选的 pair 已丢弃）")

    gt_relations = load_gt_data(args.input_file)

    co_occurrence = None
    if args.co_occurrence_threshold > 0:
        co_occurrence = load_co_occurrence_matrix(args.co_occurrence_file)

    print("\n" + "=" * 80)
    print("2. 计算三元组分数 (obj_topk=1, 每 pair 1 个谓词)")
    print("=" * 80)

    per_image_triplets = compute_triplet_scores_topk(
        pair_predictions,
        obj_predictions,
        gt_relations,
        obj_topk=1,
        co_occurrence=co_occurrence,
        co_occurrence_threshold=args.co_occurrence_threshold,
        predicate_top_ratio=args.predicate_top_ratio,
        obj_score_exp=args.obj_score_exp,
        rel_normalize=args.rel_normalize,
        softmax_temperature=args.softmax_temperature,
    )

    oracle_info = compute_oracle_recall(per_image_triplets, gt_relations)

    print("\n" + "=" * 80)
    print("3. 评估指标 (gc / nogc)")
    print("=" * 80)

    deduped_triplets = apply_predicate_dedup(per_image_triplets)
    gc_triplets = apply_graph_constraint(deduped_triplets)

    all_results = {}
    for mode_name, mode_triplets in [("gc", gc_triplets), ("nogc", per_image_triplets)]:
        mode_label = "Graph Constraint" if mode_name == "gc" else "No Graph Constraint"
        print(f"\n{'─' * 40}\n  {mode_label}\n{'─' * 40}")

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
            "recall_results": recall_results,
            "mean_recall_results": mean_recall_results,
        }

    summary = {
        "setting": "sgcls_obj_top1_rel_top1",
        "obj_topk": 1,
        "relation_per_pair": "argmax_similarity",
        "k_values": effective_k_values,
        "oracle": oracle_info,
        "metrics": {},
    }

    for mode_name in ["gc", "nogc"]:
        recall_results = all_results[mode_name]["recall_results"]
        mean_recall_results = all_results[mode_name]["mean_recall_results"]
        mode_metrics = {}
        for k in effective_k_values:
            rk = recall_results[f"recall@{k}"]
            mk = mean_recall_results[f"mean_recall@{k}"]
            mode_metrics[f"@{k}"] = {
                "recall_avg": rk["avg_recall@k"],
                "recall_overall": rk["overall_recall@k"],
                "recall_base": rk.get("avg_recall@k_base"),
                "recall_novel": rk.get("avg_recall@k_novel"),
                "mean_recall": mk["mean_recall@k"],
                "mean_recall_base": mk.get("mean_recall@k_base"),
                "mean_recall_novel": mk.get("mean_recall@k_novel"),
                "total_gt": rk["total_gt_relations"],
                "total_recalled": rk["total_recalled_relations"],
            }
        summary["metrics"][mode_name] = mode_metrics

    output_data = {
        "summary": summary,
        "gc": all_results["gc"],
        "nogc": all_results["nogc"],
    }

    if out_file:
        out_dir = os.path.dirname(os.path.abspath(out_file))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"\n  已保存: {out_file}")

    print("\n" + "=" * 80)
    print("结果摘要 (Top-1 / Top-1)")
    print("=" * 80)
    for mode_name in ["gc", "nogc"]:
        prefix = "R" if mode_name == "gc" else "ng-R"
        mprefix = "mR" if mode_name == "gc" else "ng-mR"
        recall_results = all_results[mode_name]["recall_results"]
        mean_recall_results = all_results[mode_name]["mean_recall_results"]
        label = "GC" if mode_name == "gc" else "NoGC"
        print(f"\n  [{label}]")
        for k in effective_k_values:
            rk = recall_results[f"recall@{k}"]
            mk = mean_recall_results[f"mean_recall@{k}"]
            print(
                f"    {prefix}@{k} [All] {rk['avg_recall@k']:.4f}  "
                f"(micro {rk['overall_recall@k']:.4f}, {rk['total_recalled_relations']}/{rk['total_gt_relations']})"
            )
            print(
                f"    {mprefix}@{k} [All] {mk['mean_recall@k']:.4f}  "
                f"(base {mk.get('mean_recall@k_base', 0):.4f}, novel {mk.get('mean_recall@k_novel', 0):.4f})"
            )
    print("=" * 80)


if __name__ == "__main__":
    main()
