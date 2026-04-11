"""
按 image_id 对齐 GT（subject/object 的 class_name + predicate），在 detscore_product JSON 的
results（已按分数降序）上做 top-k 三元组匹配，统计 Recall@K、按图平均 recall（macro）、
overall recall（micro），以及按谓词类的 Mean Recall@K。

默认:
  json_file = stage2_cot_filtered_pairs_test2k_swinb_stage3_argmax_global_rank_lora_detscore_product.json
  gt_file   = test_2000_images.json
"""

import argparse
import json
import statistics
from collections import defaultdict
from typing import Dict, List, Set, Tuple

# 与 evaluate_with_gt_dino.py 一致（用于 base/novel 分拆与 mean recall 分桶）
PREDICATE_CATEGORY_MAPPING = {
    "between": "base", "to": "base", "made of": "base", "looking at": "base", "along": "base",
    "laying on": "base", "using": "base", "carrying": "base", "against": "base", "mounted on": "base",
    "sitting on": "base", "flying in": "base", "covering": "base", "from": "base", "over": "base",
    "near": "base", "hanging from": "base", "across": "base", "at": "base", "above": "base",
    "watching": "base", "covered in": "base", "wearing": "base", "holding": "base", "and": "base",
    "standing on": "base", "lying on": "base", "growing on": "base", "under": "base",
    "on back of": "base", "with": "base", "has": "base", "in front of": "base", "behind": "base",
    "parked on": "base",
    "belonging to": "novel", "part of": "novel", "riding": "novel", "walking in": "novel",
    "in": "novel", "of": "novel", "painted on": "novel", "playing": "novel", "for": "novel",
    "walking on": "novel", "says": "novel", "attached to": "novel", "eating": "novel", "on": "novel",
    "wears": "novel",
}


def load_gt_data(gt_file: str) -> Tuple[Dict[int, Set[Tuple]], Dict[int, Dict[int, str]]]:
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    gt_pairs_per_image: Dict[int, Set[Tuple]] = {}
    object_id_to_class: Dict[int, Dict[int, str]] = {}

    for item in gt_data:
        image_id = int(item["image_id"])
        objects = {obj["id"]: obj["class_name"] for obj in item["objects"]}
        object_id_to_class[image_id] = objects

        gt_pairs: Set[Tuple] = set()
        for rel in item["relations"]:
            sid, oid, pred = rel["subject_id"], rel["object_id"], rel["predicate"]
            if sid in objects and oid in objects:
                gt_pairs.add((sid, oid, pred))
        gt_pairs_per_image[image_id] = gt_pairs

    total_gt = sum(len(p) for p in gt_pairs_per_image.values())
    print(f"GT: {len(gt_pairs_per_image)} images, {total_gt} relation triples\n")
    return gt_pairs_per_image, object_id_to_class


def load_predictions(json_path: str) -> Dict[int, List[Dict]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_results = data.get("results", [])
    if not raw_results:
        raise ValueError("JSON 中缺少非空 'results'")

    per_image: Dict[int, List[Dict]] = defaultdict(list)
    for r in raw_results:
        img_id = int(r["image_id"]) if not isinstance(r["image_id"], int) else r["image_id"]
        per_image[img_id].append(
            {
                "image_id": img_id,
                "subject_id": r.get("subject_id"),
                "object_id": r.get("object_id"),
                "subject": r.get("subject", r.get("subject_name", "")),
                "object": r.get("object", r.get("object_name", "")),
                "predicted_predicate": r.get("predicted_predicate", ""),
                "similarity": r.get(
                    "similarity",
                    r.get("overall_score", r.get("ranking_score", r.get("predicate_similarity", 0.0))),
                ),
            }
        )

    n_cand = sum(len(v) for v in per_image.values())
    print(f"Predictions: {len(per_image)} images, {n_cand} rows (假定每图内已按 score 降序)\n")
    return dict(per_image)


def _filter_no_bg_topk(candidates: List[Dict], k: int) -> List[Dict]:
    non_bg = [c for c in candidates if c.get("predicted_predicate") != "no relation"]
    return non_bg[:k]


def _get_recalled_pairs(
    top_k: List[Dict],
    full_gt_pairs: Set[Tuple],
    image_object_map: Dict[int, str],
) -> Set[Tuple]:
    recalled: Set[Tuple] = set()
    for cand in top_k:
        ps = cand.get("subject", "")
        po = cand.get("object", "")
        pred = cand.get("predicted_predicate", "")
        if not (ps and po and pred):
            continue
        for gt_subj_id, gt_obj_id, gt_pred in full_gt_pairs:
            if (
                gt_pred == pred
                and image_object_map.get(gt_subj_id) == ps
                and image_object_map.get(gt_obj_id) == po
            ):
                gt_pair = (gt_subj_id, gt_obj_id, gt_pred)
                if gt_pair not in recalled:
                    recalled.add(gt_pair)
                break
    return recalled


def _split_base_novel(pairs: Set[Tuple]) -> Tuple[Set, Set]:
    base, novel = set(), set()
    for p in pairs:
        cat = PREDICATE_CATEGORY_MAPPING.get(p[2], "base")
        (base if cat == "base" else novel).add(p)
    return base, novel


def calculate_recall_at_k(
    per_image_candidates: Dict[int, List[Dict]],
    gt_pairs_per_image: Dict[int, Set[Tuple]],
    object_id_to_class: Dict[int, Dict[int, str]],
    k_values: List[int],
) -> Dict:
    out: Dict = {}
    for k in k_values:
        total_gt = total_recalled = 0
        total_gt_base = total_recalled_base = 0
        total_gt_novel = total_recalled_novel = 0
        per_image_recall: List[float] = []
        per_image_recall_base: List[float] = []
        per_image_recall_novel: List[float] = []

        for image_id, candidates in per_image_candidates.items():
            full_gt = gt_pairs_per_image.get(image_id, set())
            if not full_gt:
                continue
            obj_map = object_id_to_class.get(image_id, {})
            top_k = _filter_no_bg_topk(candidates, k)
            recalled = _get_recalled_pairs(top_k, full_gt, obj_map)

            gt_base, gt_novel = _split_base_novel(full_gt)
            rec_b = recalled & gt_base
            rec_n = recalled & gt_novel

            gt_cnt = len(full_gt)
            rec_cnt = len(recalled)
            per_image_recall.append(rec_cnt / gt_cnt if gt_cnt else 0.0)
            if gt_base:
                per_image_recall_base.append(len(rec_b) / len(gt_base))
            if gt_novel:
                per_image_recall_novel.append(len(rec_n) / len(gt_novel))

            total_gt += gt_cnt
            total_recalled += rec_cnt
            total_gt_base += len(gt_base)
            total_recalled_base += len(rec_b)
            total_gt_novel += len(gt_novel)
            total_recalled_novel += len(rec_n)

        mean_recall_images = float(statistics.mean(per_image_recall)) if per_image_recall else 0.0
        overall_recall = total_recalled / total_gt if total_gt else 0.0
        mean_recall_base = float(statistics.mean(per_image_recall_base)) if per_image_recall_base else 0.0
        mean_recall_novel = float(statistics.mean(per_image_recall_novel)) if per_image_recall_novel else 0.0
        overall_base = total_recalled_base / total_gt_base if total_gt_base else 0.0
        overall_novel = total_recalled_novel / total_gt_novel if total_gt_novel else 0.0

        out[f"recall@{k}"] = {
            "mean_recall_per_image": mean_recall_images,
            "overall_recall": overall_recall,
            "num_images_with_gt": len(per_image_recall),
            "total_gt_pairs": total_gt,
            "total_recalled_pairs": total_recalled,
            "mean_recall_per_image_base": mean_recall_base,
            "mean_recall_per_image_novel": mean_recall_novel,
            "overall_recall_base": overall_base,
            "overall_recall_novel": overall_novel,
            "total_gt_base": total_gt_base,
            "total_gt_novel": total_gt_novel,
        }

        print(f"Recall@{k} (top-{k} 候选，排除 no relation):")
        print(
            f"  All:   mean(recall per image)={mean_recall_images:.4f}  "
            f"overall(micro)={overall_recall:.4f}  {total_recalled}/{total_gt}  images={len(per_image_recall)}"
        )
        print(
            f"  Base:  mean/img={mean_recall_base:.4f}  overall={overall_base:.4f}  "
            f"{total_recalled_base}/{total_gt_base}"
        )
        print(
            f"  Novel: mean/img={mean_recall_novel:.4f}  overall={overall_novel:.4f}  "
            f"{total_recalled_novel}/{total_gt_novel}"
        )
        print()
    return out


def calculate_mean_recall_predicates(
    per_image_candidates: Dict[int, List[Dict]],
    gt_pairs_per_image: Dict[int, Set[Tuple]],
    object_id_to_class: Dict[int, Dict[int, str]],
    k_values: List[int],
) -> Dict:
    all_predicates = set()
    for pairs in gt_pairs_per_image.values():
        for p in pairs:
            all_predicates.add(p[2])
    predicates = sorted(all_predicates)
    print(f"Mean Recall@K: {len(predicates)} predicate types in GT\n")

    out: Dict = {}
    for k in k_values:
        pred_stats = {p: {"hit": 0, "total": 0} for p in predicates}

        for image_id, candidates in per_image_candidates.items():
            full_gt = gt_pairs_per_image.get(image_id, set())
            if not full_gt:
                continue
            obj_map = object_id_to_class.get(image_id, {})

            gt_by_pred = defaultdict(set)
            for pair in full_gt:
                gt_by_pred[pair[2]].add(pair)
                pred_stats[pair[2]]["total"] += 1

            top_k = _filter_no_bg_topk(candidates, k)
            recalled = _get_recalled_pairs(top_k, full_gt, obj_map)

            recalled_by_pred = defaultdict(set)
            for pair in recalled:
                recalled_by_pred[pair[2]].add(pair)

            for predicate, rec_pairs in recalled_by_pred.items():
                if predicate in pred_stats:
                    pred_stats[predicate]["hit"] += len(rec_pairs & gt_by_pred.get(predicate, set()))

        valid_all, valid_base, valid_novel = [], [], []
        per_pred = {}
        for pred in predicates:
            total = pred_stats[pred]["total"]
            hit = pred_stats[pred]["hit"]
            cat = PREDICATE_CATEGORY_MAPPING.get(pred, "base")
            r = hit / total if total else 0.0
            per_pred[pred] = {"recall": r, "hit": hit, "total": total, "category": cat}
            if total > 0:
                valid_all.append(r)
                (valid_base if cat == "base" else valid_novel).append(r)

        mr = float(statistics.mean(valid_all)) if valid_all else 0.0
        mr_b = float(statistics.mean(valid_base)) if valid_base else 0.0
        mr_n = float(statistics.mean(valid_novel)) if valid_novel else 0.0

        out[f"mean_recall@{k}"] = {
            "mean_recall": mr,
            "mean_recall_base": mr_b,
            "mean_recall_novel": mr_n,
            "num_valid_predicates": len(valid_all),
            "per_predicate": per_pred,
        }

        print(f"Mean Recall@{k} (对 GT 中出现的谓词类求平均):")
        print(f"  All:   {mr:.4f}  valid predicates: {len(valid_all)}/{len(predicates)}")
        print(f"  Base:  {mr_b:.4f}  valid: {len(valid_base)}")
        print(f"  Novel: {mr_n:.4f}  valid: {len(valid_novel)}")
        print()
    return out


def load_subset_image_ids(path: str) -> Set[int]:
    """从 stage2 JSON 提取 image_id 集合（优先读 summary.image_pair_counts，兜底读 results）。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ids: Set[int] = set()
    ipc = (data.get("summary") or {}).get("image_pair_counts")
    if ipc:
        ids = {int(k) for k in ipc}
    elif "results" in data:
        for r in data["results"]:
            ids.add(int(r["image_id"]))
    if not ids:
        raise ValueError(f"无法从 {path} 提取任何 image_id")
    print(f"Subset filter: {len(ids)} images loaded from {path}\n")
    return ids


def per_image_table(
    per_image_candidates: Dict[int, List[Dict]],
    gt_pairs_per_image: Dict[int, Set[Tuple]],
    object_id_to_class: Dict[int, Dict[int, str]],
    k: int,
    max_rows: int,
) -> None:
    """打印每张图在 top-k 下的 recall（仅前 max_rows 行，避免刷屏）。"""
    rows = []
    for image_id in sorted(per_image_candidates.keys()):
        full_gt = gt_pairs_per_image.get(image_id, set())
        if not full_gt:
            continue
        obj_map = object_id_to_class.get(image_id, {})
        cands = per_image_candidates[image_id]
        top_k = _filter_no_bg_topk(cands, k)
        recalled = _get_recalled_pairs(top_k, full_gt, obj_map)
        gt_n = len(full_gt)
        rec_n = len(recalled)
        rows.append((image_id, rec_n, gt_n, rec_n / gt_n if gt_n else 0.0))

    print(f"Per-image Recall@{k} (共 {len(rows)} 张有 GT 的图；下列最多 {max_rows} 行):")
    for t in rows[:max_rows]:
        print(f"  image_id={t[0]}  recalled={t[1]}/{t[2]}  recall={t[3]:.4f}")
    if len(rows) > max_rows:
        print(f"  ... ({len(rows) - max_rows} more)")
    print()


def _run_evaluation(
    label: str,
    per_image_candidates: Dict[int, List[Dict]],
    gt_pairs_per_image: Dict[int, Set[Tuple]],
    object_id_to_class: Dict[int, Dict[int, str]],
    k_values: List[int],
    per_image_preview: int = 0,
) -> Dict:
    """对给定的候选/GT 子集跑完整 recall + mean_recall，返回汇总 dict。"""
    sep = "=" * 72
    print(f"\n{sep}")
    print(f"  {label}")
    n_img = len(per_image_candidates)
    n_gt_img = sum(1 for iid in per_image_candidates if gt_pairs_per_image.get(iid))
    print(f"  images with predictions: {n_img}   images with GT: {n_gt_img}")
    print(f"{sep}\n")

    recall_res = calculate_recall_at_k(
        per_image_candidates, gt_pairs_per_image, object_id_to_class, k_values
    )
    mr_res = calculate_mean_recall_predicates(
        per_image_candidates, gt_pairs_per_image, object_id_to_class, k_values
    )

    if per_image_preview > 0:
        for k in k_values:
            per_image_table(
                per_image_candidates, gt_pairs_per_image, object_id_to_class,
                k, per_image_preview,
            )

    return {"recall_at_k": recall_res, "mean_recall_predicates": mr_res}


def main():
    parser = argparse.ArgumentParser(
        description="detscore_product JSON 与 test_2000 GT 对齐，计算 top-k Recall 与 Mean Recall"
    )
    parser.add_argument(
        "--json_file",
        type=str,
        default="/public/home/wangby2025/plusLab/VLM2Vec/infer/eval/stage2_cot_filtered_pairs_test2k_swinb_stage3_argmax_global_rank_lora_detscore_product_intersection1926.json",
    )
    parser.add_argument(
        "--gt_file",
        type=str,
        default="/public/home/wangby2025/plusLab/data/vg/ovsgg/test_2000_images.json",
    )
    parser.add_argument(
        "--subset_json",
        type=str,
        default="",
        help="可选：只对该文件中出现的 image_id 子集额外算一套指标。"
        "支持含 summary.image_pair_counts 或 results[].image_id 的 JSON。",
    )
    parser.add_argument("--k-values", type=int, nargs="+", default=[50, 100])
    parser.add_argument("--per-image-preview", type=int, default=0, help=">0 时打印前 N 张图的 per-image recall")
    parser.add_argument("--export", type=str, default=None, help="可选：导出 JSON 汇总")
    args = parser.parse_args()

    gt_pairs_per_image, object_id_to_class = load_gt_data(args.gt_file)
    per_image_candidates = load_predictions(args.json_file)

    # ---------- 第一套：全量 ----------
    full_result = _run_evaluation(
        f"全量评测 (所有 {len(per_image_candidates)} 张预测图 / GT {len(gt_pairs_per_image)} 张)",
        per_image_candidates, gt_pairs_per_image, object_id_to_class,
        args.k_values, args.per_image_preview,
    )

    # ---------- 第二套：子集 ----------
    subset_result = None
    if args.subset_json:
        subset_ids = load_subset_image_ids(args.subset_json)
        sub_cands = {iid: v for iid, v in per_image_candidates.items() if iid in subset_ids}
        sub_gt = {iid: v for iid, v in gt_pairs_per_image.items() if iid in subset_ids}
        n_in_both = len(subset_ids & set(per_image_candidates.keys()))
        subset_result = _run_evaluation(
            f"子集评测 (subset_json 有 {len(subset_ids)} 图, 与预测交集 {n_in_both} 图)",
            sub_cands, sub_gt, object_id_to_class,
            args.k_values, args.per_image_preview,
        )

    if args.export:
        payload = {"full": full_result}
        if subset_result is not None:
            payload["subset"] = subset_result
        with open(args.export, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"Exported: {args.export}\n")

    print("Done.")


if __name__ == "__main__":
    main()
