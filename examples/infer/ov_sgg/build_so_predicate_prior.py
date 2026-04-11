#!/usr/bin/env python3
"""
从 VG 格式 JSON（训练/验证集，勿用测试集标签拟合）统计
  P(predicate | subject_class, object_class)
经 Dirichlet 平滑后取 log，供 Stage3 推理时与 embedding 分数融合：

  final_score[p] ≈ sim(p) + beta * log P(p | s_cls, o_cls)

用法:
  python build_so_predicate_prior.py \\
    --input /path/to/train.json \\
    --output /path/to/so_pair_prior.json \\
    --smoothing_alpha 1.0

输入 JSON 支持两种格式（自动检测）：

1) **场景图列表**（如 test_5000_images.json）：每项含 `objects` + `relations`，
   通过 subject_id/object_id 对齐类别。

2) **扁平三元组列表**（如本仓库 VG150/train.json、train_5000.json）：每项含
   `predicate` 与 `subject` / `object`（可为 `{"class_name": ...}` 或字符串类别名）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List

# 与 predict_scene_graph_recall_stage3.PREDICATES 顺序必须一致
PREDICATES = [
    "above", "across", "against", "along", "and", "at", "attached to", "behind",
    "belonging to", "between", "carrying", "covered in", "covering", "eating",
    "flying in", "for", "from", "growing on", "hanging from", "has", "holding",
    "in", "in front of", "laying on", "looking at", "lying on", "made of",
    "mounted on", "near", "of", "on", "on back of", "over", "painted on",
    "parked on", "part of", "playing", "riding", "says", "sitting on",
    "standing on", "to", "under", "using", "walking in", "walking on",
    "watching", "wearing", "wears", "with",
]

PRED_SET = set(PREDICATES)


def _entity_class_name(ent: Any) -> str:
    """subject / object 字段：dict 取 class_name，否则转字符串。"""
    if ent is None:
        return ""
    if isinstance(ent, dict):
        return str(ent.get("class_name", "")).strip()
    return str(ent).strip()


def build_counts_from_flat_triplets(data: List[Dict[str, Any]]):
    """
    扁平列表：每行一条关系，含 predicate、subject、object。
    返回 (pair_pred_counts, skipped)。
    """
    pair_pred_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    skipped = 0

    for item in data:
        pred = str(item.get("predicate", "")).strip()
        s_cls = _entity_class_name(item.get("subject"))
        o_cls = _entity_class_name(item.get("object"))
        if not s_cls or not o_cls or not pred:
            skipped += 1
            continue
        if pred not in PRED_SET:
            skipped += 1
            continue
        key = f"{s_cls}\t{o_cls}"
        pair_pred_counts[key][pred] += 1

    return dict(pair_pred_counts), skipped


def _detect_json_format(sample: Dict[str, Any]) -> str:
    """返回 'scene_graph' | 'flat_triplet'。"""
    if not isinstance(sample, dict):
        return "flat_triplet"
    rels = sample.get("relations")
    if isinstance(rels, list) and len(rels) > 0:
        return "scene_graph"
    if "subject" in sample and "object" in sample and "predicate" in sample:
        return "flat_triplet"
    if isinstance(rels, list):
        return "scene_graph"
    return "flat_triplet"


def _norm_id(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.isdigit():
        return int(v)
    return v


def build_counts_from_scene_graph_items(data: List[Dict[str, Any]]):
    """
    场景图列表：objects + relations。
    返回 (pair_key "s_cls\\to_cls" -> predicate -> count, skipped_relation_count)
    """
    pair_pred_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    skipped = 0

    for item in data:
        id2cls: Dict[Any, str] = {}
        for obj in item.get("objects", []):
            oid = _norm_id(obj.get("id"))
            cls_name = str(obj.get("class_name", "")).strip()
            if oid is not None and cls_name:
                id2cls[oid] = cls_name

        for rel in item.get("relations", []):
            sid = _norm_id(rel.get("subject_id"))
            oid = _norm_id(rel.get("object_id"))
            pred = str(rel.get("predicate", "")).strip()
            if sid is None or oid is None or not pred:
                skipped += 1
                continue
            s_cls = id2cls.get(sid, "")
            o_cls = id2cls.get(oid, "")
            if not s_cls or not o_cls:
                skipped += 1
                continue
            if pred not in PRED_SET:
                skipped += 1
                continue
            key = f"{s_cls}\t{o_cls}"
            pair_pred_counts[key][pred] += 1

    return dict(pair_pred_counts), skipped


def build_counts_auto(data: List[Dict[str, Any]]):
    """根据首条样本选择 flat_triplet 或 scene_graph 统计。"""
    if not data:
        return {}, 0, "empty"
    fmt = _detect_json_format(data[0])
    if fmt == "scene_graph":
        counts, sk = build_counts_from_scene_graph_items(data)
    else:
        counts, sk = build_counts_from_flat_triplets(data)
    return counts, sk, fmt


def counts_to_log_probs(
    pair_pred_counts: Dict[str, Dict[str, int]],
    smoothing_alpha: float,
) -> Dict[str, List[float]]:
    """对每个 (s,o) 在 50 类上做平滑多项式，输出 log 概率向量（与 PREDICATES 顺序一致）。"""
    alpha = max(float(smoothing_alpha), 1e-8)
    P = len(PREDICATES)
    pair_logp: Dict[str, List[float]] = {}

    for key, pred_cnt in pair_pred_counts.items():
        counts = [int(pred_cnt.get(p, 0)) for p in PREDICATES]
        total = sum(counts) + alpha * P
        probs = [(c + alpha) / total for c in counts]
        pair_logp[key] = [math.log(max(p, 1e-30)) for p in probs]

    return pair_logp


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 (subject_class, object_class) 谓词 log 先验 JSON")
    parser.add_argument("--input", type=str, required=True, help="VG 格式 JSON（建议 train，勿用 test 调参）")
    parser.add_argument("--output", type=str, required=True, help="输出 so_pair_prior.json")
    parser.add_argument(
        "--smoothing_alpha",
        type=float,
        default=1.0,
        help="对 50 类谓词的对称 Dirichlet 平滑强度（越大越接近均匀）",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"ERROR: 输入不存在: {args.input}", file=sys.stderr)
        sys.exit(1)

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        print("ERROR: 输入 JSON 须为对象列表", file=sys.stderr)
        sys.exit(1)

    pair_pred_counts, skipped, in_fmt = build_counts_auto(data)
    pair_logp = counts_to_log_probs(pair_pred_counts, args.smoothing_alpha)

    num_edges_used = sum(sum(d.values()) for d in pair_pred_counts.values())

    out = {
        "version": 1,
        "description": (
            "log P(predicate | subject_class, object_class) with symmetric Dirichlet smoothing; "
            "keys are subject_class\\tobject_class (tab). Use with predict_scene_graph_recall_stage3.py "
            "--so_prior_json and --so_prior_beta."
        ),
        "input_format_detected": in_fmt,
        "source_input": os.path.abspath(args.input),
        "predicates": list(PREDICATES),
        "smoothing_alpha": float(args.smoothing_alpha),
        "num_distinct_pairs": len(pair_logp),
        "num_train_edges_used": num_edges_used,
        "num_relations_skipped_non_vg150_pred_or_missing_cls": skipped,
        "pair_logp": pair_logp,
    }

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(
        f"Wrote {args.output}: format={in_fmt}, {len(pair_logp)} (s_cls,o_cls) keys, "
        f"{num_edges_used} edges, skipped={skipped}, alpha={args.smoothing_alpha}"
    )


if __name__ == "__main__":
    main()
