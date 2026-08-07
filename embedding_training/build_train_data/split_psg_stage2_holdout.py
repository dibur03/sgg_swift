#!/usr/bin/env python3
"""
Fixed holdout split for PSG stage2 CoT pairs.

Strategy:
  1. Greedy: pick val images to cover all base predicates, while keeping at
     least one image per predicate in train.
  2. Random fill: sample remaining val slots from eligible images (same constraint).

Then split pair-level CoT JSON by image_id into train / val outputs.

Default: 3000 val images from COCO train2017 base split.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


DEFAULT_STAGE2_DIR = Path(__file__).resolve().parent
DEFAULT_PSG_ROOT = DEFAULT_STAGE2_DIR.parent.parent

DEFAULT_IMAGES = (
    DEFAULT_PSG_ROOT
    / "datasets/scene_graph/train/psg_train_scene_graph_base_abs.json"
)
DEFAULT_COT = DEFAULT_STAGE2_DIR / "psg_train_base_cot_qwen3vl.json"
DEFAULT_SPLIT = (
    DEFAULT_PSG_ROOT
    / "datasets/scene_graph/train/psg_train_base_novel_split_summary.json"
)


def load_base_predicates(split_path: Path) -> List[str]:
    with open(split_path, encoding="utf-8") as f:
        cfg = json.load(f)
    if "predicate_split" in cfg:
        return list(cfg["predicate_split"]["base_predicates"])
    return list(cfg["base_predicates"])


def get_image_predicates(image: Dict[str, Any]) -> Set[str]:
    return {rel["predicate"] for rel in image.get("relations") or [] if rel.get("predicate")}


def build_predicate_image_map(
    images: Iterable[Dict[str, Any]],
    target_predicates: Set[str],
) -> Tuple[Dict[str, Set[Any]], Dict[Any, Set[str]]]:
    predicate_to_images: Dict[str, Set[Any]] = defaultdict(set)
    image_to_predicates: Dict[Any, Set[str]] = {}

    for image in images:
        image_id = image["image_id"]
        preds = get_image_predicates(image) & target_predicates
        image_to_predicates[image_id] = preds
        for predicate in preds:
            predicate_to_images[predicate].add(image_id)

    return predicate_to_images, image_to_predicates


def select_val_image_ids(
    images: List[Dict[str, Any]],
    target_predicates: Set[str],
    val_size: int,
    seed: int,
) -> Tuple[Set[Any], Dict[str, Any]]:
    if val_size <= 0:
        raise ValueError(f"val_size must be positive, got {val_size}")
    if val_size >= len(images):
        raise ValueError(
            f"val_size ({val_size}) must be smaller than total images ({len(images)})"
        )

    random.seed(seed)
    shuffled = images.copy()
    random.shuffle(shuffled)

    predicate_to_images, image_to_predicates = build_predicate_image_map(
        images, target_predicates
    )
    predicate_image_counts = {
        predicate: len(image_ids)
        for predicate, image_ids in predicate_to_images.items()
    }

    selected_val: Set[Any] = set()
    val_predicate_image_counts: Counter[str] = Counter()
    uncovered = set(target_predicates)

    impossible = sorted(
        predicate
        for predicate in target_predicates
        if predicate_image_counts.get(predicate, 0) < 2
    )
    if impossible:
        raise RuntimeError(
            "Cannot guarantee predicate coverage on both train and val sides: "
            "these predicates appear in fewer than 2 images under the current "
            f"image JSON: {impossible}"
        )

    def can_move_to_val(image_id: Any) -> bool:
        for predicate in image_to_predicates.get(image_id, set()):
            remaining = (
                predicate_image_counts[predicate] - val_predicate_image_counts[predicate]
            )
            if remaining <= 1:
                return False
        return True

    def add_to_val(image_id: Any) -> None:
        selected_val.add(image_id)
        for predicate in image_to_predicates.get(image_id, set()):
            val_predicate_image_counts[predicate] += 1

    # Phase 1: greedy predicate coverage.
    while uncovered and len(selected_val) < val_size:
        best_image_id: Optional[Any] = None
        best_new_coverage: Set[str] = set()

        for image in shuffled:
            image_id = image["image_id"]
            if image_id in selected_val or not can_move_to_val(image_id):
                continue

            image_predicates = image_to_predicates.get(image_id, set())
            new_coverage = image_predicates & uncovered
            if not new_coverage:
                continue

            if best_image_id is None or len(new_coverage) > len(best_new_coverage):
                best_image_id = image_id
                best_new_coverage = new_coverage

        if best_image_id is None:
            break

        add_to_val(best_image_id)
        uncovered -= best_new_coverage

    if uncovered:
        raise RuntimeError(
            "Cannot guarantee holdout predicate coverage under the current "
            "train-coverage constraint. Missing predicates after greedy coverage: "
            f"{sorted(uncovered)}"
        )

    # Phase 2: random fill to val_size.
    eligible = [
        image["image_id"]
        for image in shuffled
        if image["image_id"] not in selected_val and can_move_to_val(image["image_id"])
    ]
    need = val_size - len(selected_val)
    if need > len(eligible):
        raise RuntimeError(
            f"Cannot reach val_size={val_size}: only {len(selected_val) + len(eligible)} "
            f"eligible images under train-coverage constraint."
        )
    for image_id in random.sample(eligible, need):
        add_to_val(image_id)

    covered_in_val = {
        predicate
        for predicate in target_predicates
        if val_predicate_image_counts[predicate] > 0
    }
    covered_in_train = {
        predicate
        for predicate in target_predicates
        if predicate_image_counts.get(predicate, 0) - val_predicate_image_counts[predicate] > 0
    }
    if covered_in_val != target_predicates:
        raise RuntimeError(
            "Internal error: holdout predicate coverage was lost during random fill. "
            f"Missing predicates: {sorted(target_predicates - covered_in_val)}"
        )

    meta = {
        "seed": seed,
        "val_size": val_size,
        "total_images": len(images),
        "greedy_phase_selected": len(selected_val) - need,
        "random_fill_selected": need,
        "target_predicates": len(target_predicates),
        "predicates_covered_in_val": len(covered_in_val),
        "predicates_covered_in_train": len(covered_in_train),
        "uncovered_in_val_after_greedy": sorted(uncovered),
        "predicates_impossible_to_split_both_sides": impossible,
        "val_predicate_image_counts": dict(val_predicate_image_counts),
    }
    return selected_val, meta


def count_relation_predicates(
    images: Iterable[Dict[str, Any]],
    base_predicates: Set[str],
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for image in images:
        for rel in image.get("relations") or []:
            predicate = rel.get("predicate")
            if predicate in base_predicates:
                counts[predicate] += 1
    return counts


def count_pair_predicates(
    results: Iterable[Dict[str, Any]],
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in results:
        for predicate in row.get("gt_predicates") or []:
            if predicate:
                counts[str(predicate)] += 1
    return counts


def split_cot_results(
    results: List[Dict[str, Any]],
    val_image_ids: Set[Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    cot_image_ids = set()

    for row in results:
        image_id = row.get("image_id")
        cot_image_ids.add(image_id)
        if image_id in val_image_ids:
            val_rows.append(row)
        else:
            train_rows.append(row)

    missing_in_cot = sorted(val_image_ids - cot_image_ids)
    stats = {
        "cot_unique_images": len(cot_image_ids),
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "val_images_without_cot_pairs": len(missing_in_cot),
    }
    return train_rows, val_rows, stats


def distribution_report(
    train_counts: Counter[str],
    val_counts: Counter[str],
    base_predicates: List[str],
) -> Dict[str, Any]:
    train_total = sum(train_counts.values())
    val_total = sum(val_counts.values())
    rows = []
    l1 = 0.0

    for predicate in base_predicates:
        train_c = train_counts.get(predicate, 0)
        val_c = val_counts.get(predicate, 0)
        train_pct = train_c / train_total if train_total else 0.0
        val_pct = val_c / val_total if val_total else 0.0
        l1 += abs(train_pct - val_pct)
        rows.append(
            {
                "predicate": predicate,
                "train_count": train_c,
                "val_count": val_c,
                "train_pct": round(train_pct, 6),
                "val_pct": round(val_pct, 6),
                "pct_diff": round(val_pct - train_pct, 6),
            }
        )

    return {
        "train_total": train_total,
        "val_total": val_total,
        "l1_distribution_distance": round(l1, 6),
        "per_predicate": rows,
    }


def write_pair_json(
    path: Path,
    results: List[Dict[str, Any]],
    summary: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split PSG stage2 CoT JSON with fixed 3000-image val holdout."
    )
    parser.add_argument(
        "--images-json",
        type=Path,
        default=DEFAULT_IMAGES,
        help="Image-level base train JSON (objects + relations).",
    )
    parser.add_argument(
        "--cot-json",
        type=Path,
        default=DEFAULT_COT,
        help="Pair-level stage2 CoT JSON to split.",
    )
    parser.add_argument(
        "--split-json",
        type=Path,
        default=DEFAULT_SPLIT,
        help="JSON containing base_predicates list.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_STAGE2_DIR,
        help="Directory for outputs.",
    )
    parser.add_argument(
        "--val-size",
        type=int,
        default=3000,
        help="Number of holdout val images.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible split.",
    )
    parser.add_argument(
        "--expected-predicates",
        type=int,
        default=40,
        help="Expected number of base predicates to cover in the holdout.",
    )
    parser.add_argument(
        "--train-out",
        type=Path,
        default=None,
        help="Output train CoT JSON (default: <output-dir>/psg_train_base_cot_qwen3vl_train.json).",
    )
    parser.add_argument(
        "--val-out",
        type=Path,
        default=None,
        help="Output val CoT JSON (default: <output-dir>/psg_val_base_cot_qwen3vl_holdout3000.json).",
    )
    parser.add_argument(
        "--val-ids-out",
        type=Path,
        default=None,
        help="Output val image_id list JSON (default: <output-dir>/val_image_ids_holdout3000.json).",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    train_out = args.train_out or output_dir / "psg_train_base_cot_qwen3vl_train.json"
    val_out = args.val_out or output_dir / "psg_val_base_cot_qwen3vl_holdout3000.json"
    val_ids_out = args.val_ids_out or output_dir / "val_image_ids_holdout3000.json"
    summary_out = output_dir / "holdout_split_summary.json"

    base_predicates = load_base_predicates(args.split_json)
    if len(base_predicates) != args.expected_predicates:
        raise RuntimeError(
            f"Expected {args.expected_predicates} base predicates, "
            f"got {len(base_predicates)} from {args.split_json}"
        )
    base_set = set(base_predicates)

    print(f"Loading images: {args.images_json}")
    with open(args.images_json, encoding="utf-8") as f:
        images = json.load(f)
    print(f"  images: {len(images)}")

    print(f"Loading CoT pairs: {args.cot_json}")
    with open(args.cot_json, encoding="utf-8") as f:
        cot_data = json.load(f)
    cot_results = cot_data["results"] if isinstance(cot_data, dict) else cot_data
    print(f"  pairs: {len(cot_results)}")

    val_image_ids, selection_meta = select_val_image_ids(
        images=images,
        target_predicates=base_set,
        val_size=args.val_size,
        seed=args.seed,
    )
    train_image_ids = {image["image_id"] for image in images} - val_image_ids

    train_images = [image for image in images if image["image_id"] in train_image_ids]
    val_images = [image for image in images if image["image_id"] in val_image_ids]

    train_rows, val_rows, cot_split_stats = split_cot_results(cot_results, val_image_ids)

    image_train_pred = count_relation_predicates(train_images, base_set)
    image_val_pred = count_relation_predicates(val_images, base_set)
    pair_train_pred = count_pair_predicates(train_rows)
    pair_val_pred = count_pair_predicates(val_rows)

    split_summary = {
        "strategy": "greedy_base_predicate_coverage_then_random_fill",
        "images_json": str(args.images_json.resolve()),
        "cot_json": str(args.cot_json.resolve()),
        "split_json": str(args.split_json.resolve()),
        "seed": args.seed,
        "val_size": args.val_size,
        "selection": selection_meta,
        "images": {
            "train_images": len(train_images),
            "val_images": len(val_images),
            "distribution": distribution_report(
                image_train_pred, image_val_pred, base_predicates
            ),
        },
        "cot_pairs": {
            **cot_split_stats,
            "distribution": distribution_report(
                pair_train_pred, pair_val_pred, base_predicates
            ),
        },
        "outputs": {
            "train_out": str(train_out.resolve()),
            "val_out": str(val_out.resolve()),
            "val_ids_out": str(val_ids_out.resolve()),
        },
    }

    cot_source_summary = dict(cot_data.get("summary") or {})
    train_summary = {
        **cot_source_summary,
        "holdout_split": {
            "role": "train",
            **{k: v for k, v in split_summary.items() if k != "outputs"},
        },
    }
    val_summary = {
        **cot_source_summary,
        "holdout_split": {
            "role": "val",
            "val_image_ids_file": str(val_ids_out.resolve()),
            **{k: v for k, v in split_summary.items() if k != "outputs"},
        },
    }

    write_pair_json(train_out, train_rows, train_summary)
    write_pair_json(val_out, val_rows, val_summary)

    val_ids_payload = {
        "seed": args.seed,
        "val_size": len(val_image_ids),
        "strategy": "greedy_base_predicate_coverage_then_random_fill",
        "image_ids": sorted(val_image_ids),
    }
    with open(val_ids_out, "w", encoding="utf-8") as f:
        json.dump(val_ids_payload, f, ensure_ascii=False, indent=2)
        f.write("\n")

    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(split_summary, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print("\n=== Holdout split complete ===")
    print(f"val images: {len(val_images)} | train images: {len(train_images)}")
    print(f"val pairs: {len(val_rows)} | train pairs: {len(train_rows)}")
    print(
        "predicates covered in val (image relations): "
        f"{selection_meta['predicates_covered_in_val']}/{len(base_predicates)}"
    )
    if selection_meta["uncovered_in_val_after_greedy"]:
        print(
            "warning: predicates still missing in val after greedy phase: "
            f"{selection_meta['uncovered_in_val_after_greedy']}"
        )
    if selection_meta["predicates_impossible_to_split_both_sides"]:
        print(
            "warning: predicates appear in fewer than 2 images: "
            f"{selection_meta['predicates_impossible_to_split_both_sides']}"
        )
    print(
        "pair-level L1 distribution distance (train vs val): "
        f"{split_summary['cot_pairs']['distribution']['l1_distribution_distance']}"
    )
    print(f"wrote train: {train_out}")
    print(f"wrote val:   {val_out}")
    print(f"wrote ids:   {val_ids_out}")
    print(f"wrote stats: {summary_out}")


if __name__ == "__main__":
    main()
