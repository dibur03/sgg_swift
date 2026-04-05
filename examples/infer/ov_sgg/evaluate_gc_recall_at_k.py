"""
Graph Constraint (GC) 风格的 R@K / mR@K 评估

适配 Stage3 (`predict_scene_graph_recall_stage3.py`) 的 JSON：
- 对每个有序物体对，在 50 个谓词相似度上做 argmax → 每对仅 1 个三元组（与 RAHP/VG150 主指标 SGRecall 的 GC 设定一致）
- 再按该三元组的 similarity 在全图范围内排序，取 Top-K 计算召回

注意：
- 必须使用「每张图完整候选」`per_image_all_candidates`（含每对 ×50 条），否则无法正确 argmax。
- 若只有 `per_image_top100_candidates`，脚本会给出警告：该字段是全局截断，不能保证每对上的 argmax 仍在列表中。
- 输出含 **base / novel 谓词** 分项（OvR 划分，与 `sgcls/sgcls_evaluator.py` 中 `PREDICATE_CATEGORY_MAPPING` 一致）：
  macro R@K 只对「该图该子集 GT 非空」的图取平均；micro 为全局 hit/gt。

用法示例：
  python evaluate_gc_recall_at_k.py \\
    --json_file /path/to/stage3_output.json \\
    --gt_file /path/to/test_2000_images.json \\
    --k-values 20 50 100 \\
    --export /path/to/gc_eval.json

  # 不传参数时使用下方默认路径（与 predict_scene_graph_recall_stage3.py 一致）
"""

from __future__ import annotations

# 与 predict_scene_graph_recall_stage3.py 默认配置对齐
DEFAULT_STAGE3_JSON = (
    "/public/home/xiaojw2025/Data/stage3/qwen3vl_4b_2000_alltop1.json"
)
DEFAULT_GT_JSON = (
    "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json"
)
DEFAULT_EXPORT_JSON = (
    "/public/home/xiaojw2025/Data/stage3/qwen3vl_4b_2000_norelation_filter_15_noallpair_gc_eval.json"
)

import argparse
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np

# 与 Stage3 PREDICATES 顺序一致（用于 mR 聚合时类别集合）
VG150_PREDICATES_50 = [
    "above", "across", "against", "along", "and", "at", "attached to", "behind",
    "belonging to", "between", "carrying", "covered in", "covering", "eating",
    "flying in", "for", "from", "growing on", "hanging from", "has", "holding",
    "in", "in front of", "laying on", "looking at", "lying on", "made of",
    "mounted on", "near", "of", "on", "on back of", "over", "painted on",
    "parked on", "part of", "playing", "riding", "says", "sitting on",
    "standing on", "to", "under", "using", "walking in", "walking on",
    "watching", "wearing", "wears", "with",
]

# OvR 谓词划分：与 sgcls/sgcls_evaluator.py、evaluate_with_gt.py 一致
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
    "walking on": "base", "watching": "base", "wearing": "base", "wears": "base", "with": "base",
}

VG150_PREDICATES_BASE = [p for p in VG150_PREDICATES_50 if PREDICATE_CATEGORY_MAPPING.get(p) == "base"]
VG150_PREDICATES_NOVEL = [p for p in VG150_PREDICATES_50 if PREDICATE_CATEGORY_MAPPING.get(p) == "novel"]


def predicate_split(pred: str) -> str:
    """返回 'base' 或 'novel'；未知谓词按 base 计（与 sgcls_evaluator 一致）。"""
    return PREDICATE_CATEGORY_MAPPING.get(pred, "base")


def split_gt_by_predicate_category(full_gt: Set[Tuple]) -> Tuple[Set[Tuple], Set[Tuple]]:
    """将 GT 三元组按谓词划分为 base / novel。"""
    gt_base: Set[Tuple] = set()
    gt_novel: Set[Tuple] = set()
    for t in full_gt:
        pred = t[2]
        (gt_base if predicate_split(pred) == "base" else gt_novel).add(t)
    return gt_base, gt_novel


def mean_recall_from_per_pred(
    per_pred: Dict[str, Dict[str, Any]],
    predicate_subset: List[str],
) -> float:
    """在已有 per_predicate_gc_recall 上，对子集谓词做 mean recall（仅 total>0 的类）。"""
    recalls: List[float] = []
    for p in predicate_subset:
        info = per_pred.get(p, {})
        t = info.get("total", 0)
        r = info.get("recall")
        if t > 0 and r is not None:
            recalls.append(float(r))
    return float(np.mean(recalls)) if recalls else 0.0


def load_gt_data(gt_file: str) -> Tuple[Dict[Any, Set[Tuple]], Dict[Any, Dict[Any, str]]]:
    """与 evaluate_with_gt 一致：GT 三元组 (subject_id, object_id, predicate)。"""
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    gt_pairs_per_image: Dict[Any, Set[Tuple]] = {}
    object_id_to_class: Dict[Any, Dict[Any, str]] = {}

    for item in gt_data:
        image_id = item["image_id"]
        objects = {obj["id"]: obj["class_name"] for obj in item["objects"]}
        object_id_to_class[image_id] = objects
        gt_pairs: Set[Tuple] = set()
        for rel in item["relations"]:
            sid, oid = rel["subject_id"], rel["object_id"]
            pred = rel["predicate"]
            if sid in objects and oid in objects:
                gt_pairs.add((sid, oid, pred))
        gt_pairs_per_image[image_id] = gt_pairs

    return gt_pairs_per_image, object_id_to_class


def _normalize_image_id(key: Union[str, int]) -> Any:
    if isinstance(key, str) and key.isdigit():
        return int(key)
    return key


def get_per_image_full_candidates(data: Dict[str, Any]) -> Tuple[Optional[Dict[Any, List[dict]]], str]:
    """
    优先使用 per_image_all_candidates（GC 必需）；
    否则尝试从 all_candidates 按 image_id 分组。
    """
    if "per_image_all_candidates" in data and data["per_image_all_candidates"]:
        return data["per_image_all_candidates"], "per_image_all_candidates"
    if "all_candidates" in data and data["all_candidates"]:
        grouped: Dict[Any, List[dict]] = defaultdict(list)
        for cand in data["all_candidates"]:
            grouped[cand["image_id"]].append(cand)
        return dict(grouped), "all_candidates(grouped)"
    return None, ""


def build_gc_ranked_triplets(
    candidates: List[dict],
) -> List[Tuple[Any, Any, str, float]]:
    """
    GC：每个 (subject_id, object_id) 仅保留 similarity 最大的谓词预测，再按 similarity 全局排序。

    返回列表 [(subject_id, object_id, predicate, similarity), ...]，按 similarity 降序。
    """
    groups: Dict[Tuple[Any, Any], List[dict]] = defaultdict(list)
    for c in candidates:
        pred = c.get("predicted_predicate") or ""
        if pred == "no relation":
            continue
        sid = c.get("subject_id")
        oid = c.get("object_id")
        if sid is None or oid is None:
            continue
        groups[(sid, oid)].append(c)

    ranked: List[Tuple[Any, Any, str, float]] = []
    for (sid, oid), group in groups.items():
        best = max(group, key=lambda x: float(x.get("similarity", float("-inf"))))
        ranked.append(
            (sid, oid, str(best["predicted_predicate"]), float(best["similarity"]))
        )
    ranked.sort(key=lambda x: x[3], reverse=True)
    return ranked


def recall_at_k_one_image(
    full_gt: Set[Tuple],
    gc_ranked: List[Tuple[Any, Any, str, float]],
    k: int,
) -> Tuple[float, int, int, int]:
    """
    单张图 GC R@K。
    返回 (recall, hit_count, gt_count, min(k, len(ranked)))。
    """
    n_gt = len(full_gt)
    if n_gt == 0:
        return 0.0, 0, 0, 0

    top = gc_ranked[: min(k, len(gc_ranked))]
    top_triples: Set[Tuple] = {(a, b, p) for (a, b, p, _) in top}
    hit = len(full_gt & top_triples)
    return hit / n_gt, hit, n_gt, len(top)


def gc_mean_recall_at_k(
    gt_pairs_per_image: Dict[Any, Set[Tuple]],
    per_image_candidates: Dict[Any, List[dict]],
    k: int,
    predicate_list: List[str],
) -> Tuple[float, Dict[str, Dict[str, Any]]]:
    """
    GC 下的谓词 mean recall：每个谓词类 r，先算全数据上 recall_r = hit_r / total_r，再对出现的谓词类取平均。
    （与常见「全数据集按类聚合」的 mR 一致。）
    """
    total_per_pred = defaultdict(int)
    hit_per_pred = defaultdict(int)

    for image_id, candidates in per_image_candidates.items():
        gid = _normalize_image_id(image_id)
        full_gt = gt_pairs_per_image.get(gid, set()) | gt_pairs_per_image.get(image_id, set())
        if not full_gt:
            continue

        gc_ranked = build_gc_ranked_triplets(candidates)
        top = gc_ranked[: min(k, len(gc_ranked))]
        top_triples = {(a, b, p) for (a, b, p, _) in top}

        for sid, oid, pred in full_gt:
            total_per_pred[pred] += 1
            if (sid, oid, pred) in top_triples:
                hit_per_pred[pred] += 1

    per_pred: Dict[str, Dict[str, Any]] = {}
    recalls: List[float] = []
    for p in predicate_list:
        t = total_per_pred.get(p, 0)
        h = hit_per_pred.get(p, 0)
        r = (h / t) if t > 0 else None
        per_pred[p] = {"recall": r, "hit": h, "total": t}
        if t > 0 and r is not None:
            recalls.append(r)

    mean_r = float(np.mean(recalls)) if recalls else 0.0
    return mean_r, per_pred


def run_gc_eval(
    data: Dict[str, Any],
    gt_pairs_per_image: Dict[Any, Set[Tuple]],
    k_values: List[int],
) -> Dict[str, Any]:
    per_image_candidates, source = get_per_image_full_candidates(data)
    if per_image_candidates is None:
        raise ValueError(
            "JSON 中缺少 per_image_all_candidates 或 all_candidates，无法进行 GC argmax。"
        )

    used_top100_warning = False
    if source != "per_image_all_candidates" and "per_image_top100_candidates" in data:
        used_top100_warning = True

    results: Dict[str, Any] = {
        "candidate_source": source,
        "warning_top100_truncation": used_top100_warning,
        "k_values": k_values,
        "per_k": {},
    }

    # 统一 image_id：gt 的 key 可能是 int，JSON 的 key 可能是 str
    all_image_keys = set()
    for k in per_image_candidates.keys():
        all_image_keys.add(k)
        all_image_keys.add(_normalize_image_id(k))

    for k in k_values:
        image_recalls: List[float] = []
        image_recalls_base: List[float] = []
        image_recalls_novel: List[float] = []
        total_gt = 0
        total_hit = 0
        total_gt_base = 0
        total_hit_base = 0
        total_gt_novel = 0
        total_hit_novel = 0

        for image_id, candidates in per_image_candidates.items():
            gid = _normalize_image_id(image_id)
            full_gt = gt_pairs_per_image.get(gid)
            if full_gt is None:
                full_gt = gt_pairs_per_image.get(image_id, set())
            if not full_gt:
                continue

            gc_ranked = build_gc_ranked_triplets(candidates)
            rec, hit, n_gt, _ = recall_at_k_one_image(full_gt, gc_ranked, k)
            image_recalls.append(rec)
            total_gt += n_gt
            total_hit += hit

            gt_b, gt_n = split_gt_by_predicate_category(full_gt)
            top = gc_ranked[: min(k, len(gc_ranked))]
            top_triples: Set[Tuple] = {(a, b, p) for (a, b, p, _) in top}
            if gt_b:
                hit_b = len(gt_b & top_triples)
                image_recalls_base.append(hit_b / len(gt_b))
                total_gt_base += len(gt_b)
                total_hit_base += hit_b
            if gt_n:
                hit_n = len(gt_n & top_triples)
                image_recalls_novel.append(hit_n / len(gt_n))
                total_gt_novel += len(gt_n)
                total_hit_novel += hit_n

        avg_recall = float(np.mean(image_recalls)) if image_recalls else 0.0
        overall_recall = total_hit / total_gt if total_gt > 0 else 0.0
        avg_recall_base = (
            float(np.mean(image_recalls_base)) if image_recalls_base else 0.0
        )
        avg_recall_novel = (
            float(np.mean(image_recalls_novel)) if image_recalls_novel else 0.0
        )
        micro_base = total_hit_base / total_gt_base if total_gt_base > 0 else 0.0
        micro_novel = total_hit_novel / total_gt_novel if total_gt_novel > 0 else 0.0

        mr, per_pred = gc_mean_recall_at_k(
            gt_pairs_per_image, per_image_candidates, k, VG150_PREDICATES_50
        )
        mr_base = mean_recall_from_per_pred(per_pred, VG150_PREDICATES_BASE)
        mr_novel = mean_recall_from_per_pred(per_pred, VG150_PREDICATES_NOVEL)

        results["per_k"][k] = {
            "gc_r_at_k_avg_over_images": avg_recall,
            "gc_r_at_k_micro_over_pairs": overall_recall,
            "num_images_evaluated": len(image_recalls),
            "total_gt_pairs": total_gt,
            "total_hit_pairs": total_hit,
            "gc_mean_recall_at_k": mr,
            "per_predicate_gc_recall": per_pred,
            # base / novel 谓词（与 OvR 文献一致）
            "gc_r_at_k_avg_over_images_base": avg_recall_base,
            "gc_r_at_k_avg_over_images_novel": avg_recall_novel,
            "gc_r_at_k_micro_over_pairs_base": micro_base,
            "gc_r_at_k_micro_over_pairs_novel": micro_novel,
            "num_images_with_base_gt": len(image_recalls_base),
            "num_images_with_novel_gt": len(image_recalls_novel),
            "total_gt_pairs_base": total_gt_base,
            "total_gt_pairs_novel": total_gt_novel,
            "total_hit_pairs_base": total_hit_base,
            "total_hit_pairs_novel": total_hit_novel,
            "gc_mean_recall_at_k_base": mr_base,
            "gc_mean_recall_at_k_novel": mr_novel,
        }

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="GC 标准 R@K（适配 Stage3 嵌入推理结果）")
    parser.add_argument(
        "--json_file",
        type=str,
        default=DEFAULT_STAGE3_JSON,
        help=f"Stage3 输出的 JSON（默认: {DEFAULT_STAGE3_JSON}）",
    )
    parser.add_argument(
        "--gt_file",
        type=str,
        default=DEFAULT_GT_JSON,
        help=f"VG 格式 GT JSON（默认: {DEFAULT_GT_JSON}）",
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[20, 50, 100],
        help="R@K / mR@K 的 K 列表，默认 20 50 100",
    )
    parser.add_argument(
        "--export",
        type=str,
        default=DEFAULT_EXPORT_JSON,
        help=f"导出 JSON 结果路径（默认: {DEFAULT_EXPORT_JSON}；传空字符串表示不导出）",
    )
    args = parser.parse_args()

    with open(args.json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    gt_pairs_per_image, _ = load_gt_data(args.gt_file)
    results = run_gc_eval(data, gt_pairs_per_image, args.k_values)

    print("=" * 72)
    print("Graph Constraint (GC) R@K — 每对谓词 argmax 后全图排序")
    print("=" * 72)
    print(f"候选来源: {results['candidate_source']}")
    if results.get("warning_top100_truncation"):
        print(
            "⚠️  提示: 未使用 per_image_all_candidates；若仅用全局截断列表，GC argmax 可能不完整。"
        )

    for k in args.k_values:
        block = results["per_k"][k]
        print(f"\n--- K = {k} ---")
        print(
            f"  GC R@K（按图平均 / macro）: {block['gc_r_at_k_avg_over_images']:.4f}  "
            f"  [{block['num_images_evaluated']} 张有 GT 的图]"
        )
        print(
            f"  GC R@K（全局 micro）:     {block['gc_r_at_k_micro_over_pairs']:.4f}  "
            f"  ({block['total_hit_pairs']}/{block['total_gt_pairs']} GT 三元组)"
        )
        print(f"  GC mR@K（按谓词类平均）:   {block['gc_mean_recall_at_k']:.4f}")
        print(
            f"  ├─ base 谓词  R@K macro: {block['gc_r_at_k_avg_over_images_base']:.4f}  "
            f"[{block['num_images_with_base_gt']} 张图含 base GT] | "
            f"micro: {block['gc_r_at_k_micro_over_pairs_base']:.4f}  "
            f"({block['total_hit_pairs_base']}/{block['total_gt_pairs_base']}) | "
            f"mR@K: {block['gc_mean_recall_at_k_base']:.4f}"
        )
        print(
            f"  └─ novel 谓词 R@K macro: {block['gc_r_at_k_avg_over_images_novel']:.4f}  "
            f"[{block['num_images_with_novel_gt']} 张图含 novel GT] | "
            f"micro: {block['gc_r_at_k_micro_over_pairs_novel']:.4f}  "
            f"({block['total_hit_pairs_novel']}/{block['total_gt_pairs_novel']}) | "
            f"mR@K: {block['gc_mean_recall_at_k_novel']:.4f}"
        )

    export_path = (args.export or "").strip()
    if export_path:
        out = {
            "json_file": args.json_file,
            "gt_file": args.gt_file,
            "results": results,
        }
        os.makedirs(os.path.dirname(export_path) or ".", exist_ok=True)
        with open(export_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\n已写入: {export_path}")

    print("=" * 72)


if __name__ == "__main__":
    main()
