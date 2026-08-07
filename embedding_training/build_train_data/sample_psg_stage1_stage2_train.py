#!/usr/bin/env python3
"""
Build PSG stage1 and stage2 training JSONs from the held-out train CoT export.

Stage1 mirrors the sgdet stage1 setup:
  base CoT rows -> per-predicate capped downsampling -> query/label pairs

Stage2 mirrors the sgdet stage2 setup:
  base CoT rows -> soft balanced resampling -> per-predicate capped downsampling

The stage2 cap is scaled for PSG so stage2 remains close to stage1 in item
count, matching the sgdet stage1/stage2 ratio instead of copying sgdet's
absolute cap numbers.

Both pipelines use the PSG base predicate split and deterministic seed=42.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple


DEFAULT_STAGE2_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = DEFAULT_STAGE2_DIR / "psg_train_base_cot_qwen3vl_train.json"
DEFAULT_SPLIT = (
    DEFAULT_STAGE2_DIR.parent.parent
    / "datasets/scene_graph/train/psg_train_base_novel_split_summary.json"
)
DEFAULT_STAGE1_PAIRS = (
    DEFAULT_STAGE2_DIR / "psg_train_base_cot_qwen3vl_train_stage1_predcap_pairs.json"
)
DEFAULT_STAGE2_COT = (
    DEFAULT_STAGE2_DIR
    / "psg_train_base_cot_qwen3vl_train_stage2_softbal_alpha0.6_predcap.json"
)
DEFAULT_STATS = (
    DEFAULT_STAGE2_DIR / "psg_train_base_cot_qwen3vl_train_sample_stats.json"
)


def load_base_predicates(split_path: Path) -> Set[str]:
    with open(split_path, encoding="utf-8") as f:
        cfg = json.load(f)
    if "predicate_split" in cfg:
        return set(cfg["predicate_split"]["base_predicates"])
    return set(cfg["base_predicates"])


def load_results(path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return {}, data
    return dict(data.get("summary") or {}), list(data.get("results") or [])


def row_predicates(row: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for predicate in row.get("gt_predicates") or []:
        text = str(predicate).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def count_base_occurrences(
    results: Iterable[Dict[str, Any]],
    base_predicates: Set[str],
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in results:
        for predicate in row_predicates(row):
            if predicate in base_predicates:
                counts[predicate] += 1
    return counts


def soft_balance_resample(
    results: List[Dict[str, Any]],
    base_predicates: Set[str],
    *,
    alpha: float,
    eps: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed)
    counts_before = count_base_occurrences(results, base_predicates)
    weights_by_pred = {
        predicate: (float(count) + eps) ** (-alpha)
        for predicate, count in counts_before.items()
    }

    row_weights: List[float] = []
    for row in results:
        weight = sum(
            weights_by_pred[predicate]
            for predicate in row_predicates(row)
            if predicate in base_predicates
        )
        if weight <= 0.0 or not math.isfinite(weight):
            raise RuntimeError(
                "Invalid sample weight for row "
                f"image_id={row.get('image_id')} subject_id={row.get('subject_id')} "
                f"object_id={row.get('object_id')}"
            )
        row_weights.append(weight)

    sampled_indices = rng.choices(
        range(len(results)),
        weights=row_weights,
        k=len(results),
    )
    sampled = [results[index] for index in sampled_indices]
    counts_after = count_base_occurrences(sampled, base_predicates)

    return sampled, {
        "alpha": alpha,
        "weight_mode": "inverse_power",
        "eps": eps,
        "seed": seed,
        "resample_with_replacement": True,
        "original_results": len(results),
        "resampled_results": len(sampled),
        "base_predicate_occurrence_top10_before": counts_before.most_common(10),
        "base_predicate_occurrence_top10_after": counts_after.most_common(10),
    }


def cap_stage1(count: int) -> int:
    if count >= 10000:
        return 2000
    if count >= 1000:
        return 1500
    return count


def cap_stage2(count: int) -> int:
    if count >= 10000:
        return 500
    if count >= 1000:
        return 400
    return count


def predicate_cap_sample(
    results: List[Dict[str, Any]],
    *,
    cap_fn,
    seed: int,
    rule: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed)
    pred_to_indices: Dict[str, List[int]] = defaultdict(list)
    empty_gt_indices: List[int] = []

    for index, row in enumerate(results):
        predicates = row_predicates(row)
        if not predicates:
            empty_gt_indices.append(index)
            continue
        for predicate in predicates:
            pred_to_indices[predicate].append(index)

    final_indices: Set[int] = set(empty_gt_indices)
    per_predicate: List[Dict[str, Any]] = []
    for predicate in sorted(pred_to_indices):
        indices = pred_to_indices[predicate]
        cap = cap_fn(len(indices))
        draw_n = min(len(indices), cap)
        chosen = rng.sample(indices, draw_n)
        final_indices.update(chosen)
        per_predicate.append(
            {
                "predicate": predicate,
                "original_count": len(indices),
                "draw_count": draw_n,
                "downsampled": len(indices) > draw_n,
            }
        )

    output = [results[index] for index in final_indices]
    rng.shuffle(output)
    final_counts = count_base_occurrences(output, set(pred_to_indices))

    return output, {
        "seed": seed,
        "original_results": len(results),
        "output_results": len(output),
        "empty_gt_rows_kept": len(empty_gt_indices),
        "predicates_in_data": len(pred_to_indices),
        "get_cap_rule": rule,
        "per_predicate": [
            {
                **item,
                "final_count": final_counts.get(item["predicate"], 0),
            }
            for item in per_predicate
        ],
    }


def extract_final_summary_pair(description: str) -> Tuple[str | None, str | None, str | None]:
    if not description or not description.strip():
        return None, None, "empty stage2_generated_description"

    open_match = re.search(r"<FINAL_SUMMARY\s*>", description, re.IGNORECASE)
    if open_match is None:
        return None, None, "missing FINAL_SUMMARY"

    close_match = re.search(
        r"</FINAL_SUMMARY\s*>",
        description[open_match.end() :],
        re.IGNORECASE,
    )
    start = open_match.start()
    if close_match is None:
        end = len(description)
    else:
        end = open_match.end() + close_match.end()

    query = description[:start].strip()
    label = description[start:end].strip()
    if not label:
        return None, None, "empty FINAL_SUMMARY block"
    return query, label, None


def build_stage1_pairs(results: List[Dict[str, Any]]) -> Tuple[List[Dict[str, str]], Counter[str]]:
    pairs: List[Dict[str, str]] = []
    skipped: Counter[str] = Counter()
    for row in results:
        query, label, error = extract_final_summary_pair(
            row.get("stage2_generated_description") or ""
        )
        if error or label is None:
            skipped[error or "unknown"] += 1
            continue
        pairs.append({"query": query or "", "label": label})
    return pairs, skipped


def predicate_stats(results: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Counter[str] = Counter()
    row_count = 0
    positive_count = 0
    multi_positive_rows = 0
    for row in results:
        row_count += 1
        predicates = row_predicates(row)
        if len(predicates) > 1:
            multi_positive_rows += 1
        positive_count += len(predicates)
        counts.update(predicates)

    return {
        "rows": row_count,
        "unique_predicates": len(counts),
        "total_positive_occurrences": positive_count,
        "avg_unique_predicates_per_row": positive_count / row_count if row_count else 0.0,
        "multi_positive_rows": multi_positive_rows,
        "top20": counts.most_common(20),
        "all_counts": dict(sorted(counts.items())),
    }


def write_json(path: Path, obj: Any, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=None if compact else 2)
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--split-json", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--stage1-output", type=Path, default=DEFAULT_STAGE1_PAIRS)
    parser.add_argument("--stage2-output", type=Path, default=DEFAULT_STAGE2_COT)
    parser.add_argument("--stats-output", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()

    base_predicates = load_base_predicates(args.split_json)
    source_summary, source_results = load_results(args.input_json)
    if not source_results:
        raise RuntimeError(f"No results found in {args.input_json}")

    stage1_capped, stage1_cap_summary = predicate_cap_sample(
        source_results,
        cap_fn=cap_stage1,
        seed=args.seed,
        rule="10000+ -> 2000; 1000-9999 -> 1500; <1000 -> keep all",
    )
    stage1_pairs, stage1_skipped = build_stage1_pairs(stage1_capped)
    write_json(args.stage1_output, stage1_pairs, compact=args.compact)

    softbalanced, soft_summary = soft_balance_resample(
        source_results,
        base_predicates,
        alpha=args.alpha,
        eps=args.eps,
        seed=args.seed,
    )
    stage2_capped, stage2_cap_summary = predicate_cap_sample(
        softbalanced,
        cap_fn=cap_stage2,
        seed=args.seed,
        rule="10000+ -> 500; 1000-9999 -> 400; <1000 -> keep all",
    )

    stage2_summary = dict(source_summary)
    stage2_summary["psg_soft_balance_resample"] = soft_summary
    stage2_summary["psg_stage2_predicate_cap_sample"] = stage2_cap_summary
    stage2_summary["source_json"] = str(args.input_json.resolve())
    stage2_summary["split_json"] = str(args.split_json.resolve())
    stage2_summary["output_note"] = (
        "PSG stage2 complete CoT training data: soft-balance resampling followed "
        "by per-predicate capped downsampling. Stage2 caps are scaled to keep "
        "the stage2/stage1 item-count ratio close to the sgdet setup."
    )
    write_json(
        args.stage2_output,
        {"summary": stage2_summary, "results": stage2_capped},
        compact=args.compact,
    )

    stage1_stats = predicate_stats(stage1_capped)
    stage2_stats = predicate_stats(stage2_capped)
    write_json(
        args.stats_output,
        {
            "source_json": str(args.input_json.resolve()),
            "split_json": str(args.split_json.resolve()),
            "stage1_output": str(args.stage1_output.resolve()),
            "stage2_output": str(args.stage2_output.resolve()),
            "stage1_cap_sample": stage1_cap_summary,
            "stage1_pair_extraction": {
                "pairs": len(stage1_pairs),
                "skipped": dict(stage1_skipped),
            },
            "stage1_predicate_stats_before_pair_extraction": stage1_stats,
            "stage2_soft_balance_resample": soft_summary,
            "stage2_cap_sample": stage2_cap_summary,
            "stage2_predicate_stats": stage2_stats,
        },
        compact=args.compact,
    )

    print("=== Outputs ===")
    print(f"stage1 pairs: {args.stage1_output}")
    print(f"stage2 cot:   {args.stage2_output}")
    print(f"stats:        {args.stats_output}")
    print()
    print("=== Counts ===")
    print(f"source rows: {len(source_results)}")
    print(
        f"stage1 capped rows: {len(stage1_capped)}; "
        f"stage1 query/label pairs: {len(stage1_pairs)}; "
        f"skipped: {dict(stage1_skipped)}"
    )
    print(
        f"stage2 softbalanced rows: {len(softbalanced)}; "
        f"stage2 capped rows: {len(stage2_capped)}"
    )
    print()
    print("=== Stage1 predicate stats before pair extraction ===")
    print(json.dumps(stage1_stats, ensure_ascii=False, indent=2))
    print()
    print("=== Stage2 predicate stats ===")
    print(json.dumps(stage2_stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
