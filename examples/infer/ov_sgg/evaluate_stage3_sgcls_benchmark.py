#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
在 **PredCls** 或 **SGCLS** 设定下，用与 Scene-Graph-Benchmark.pytorch 相同的 SGG 指标
评估 Stage3 输出（predict_scene_graph_recall_stage3.py）。

与「新仓库」Scene-Graph-Benchmark.pytorch 的关系（请务必读）：
  - **不是**在运行时执行该仓库里的 `tools/relation_test_net.py`，也**不是** `import maskrcnn_benchmark`
    再跑官方推理管线。
  - **是**把该仓库中 `maskrcnn_benchmark/data/datasets/evaluation/vg/sgg_eval.py` 的公式与流程
    摘录为同目录下的 `sgg_eval_benchmark_numpy.py`（纯 NumPy，IoU 与官方 `boxlist_iou` 的 TO_REMOVE=1
    一致），单图逻辑对齐 `vg_eval.py` 里的 `evaluate_relation_of_one_image`（PredCls/SGCLS 分支）。
  - 因此：指标定义与官方一致；实现路径与「直接跑整个 Benchmark 工程」不同，便于用你的 JSON 数据接口。

数据接口与推理脚本一致：
  - `--input_file`: VG 风格 JSON 列表（image_id, objects[id, class_name, bbox], relations）
  - `--stage3_result`: Stage3 保存的 JSON，需含 `per_image_all_candidates`

`--mode predcls`：GT 框 + GT 物体类别，只评关系（与官方 PredCls 一致）。
`--mode sgcls`：GT 框 + 物体类别由 `--object_labels` 指定（gt / predicted）。

示例：
  python evaluate_stage3_sgcls_benchmark.py --mode predcls \\
    --input_file /path/to/test.json --stage3_result /path/to/stage3.json

  python evaluate_stage3_sgcls_benchmark.py --mode sgcls \\
    --input_file /path/to/test.json --stage3_result /path/to/stage3.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple, Union

import numpy as np

_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

from sgg_eval_benchmark_numpy import (
    SGMeanRecall,
    SGNGMeanRecall,
    SGNoGraphConstraintRecall,
    SGPairAccuracy,
    SGRecall,
)


def _norm_image_key(image_id: Union[int, str]) -> str:
    return str(image_id)


def load_vg_dicts(vg_dict_path: str) -> Tuple[Dict[str, int], Dict[str, int], List[str]]:
    with open(vg_dict_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    label_to_idx: Dict[str, int] = info["label_to_idx"]
    predicate_to_idx: Dict[str, int] = info["predicate_to_idx"]
    max_pi = max(predicate_to_idx.values())
    ind_to_predicates = [""] * (max_pi + 1)
    for name, idx in predicate_to_idx.items():
        ind_to_predicates[idx] = name
    return label_to_idx, predicate_to_idx, ind_to_predicates


def build_object_index(objects: List[dict]) -> Tuple[Dict[Union[int, str], int], List[dict]]:
    sorted_objs = sorted(objects, key=lambda o: o["id"])
    id_to_idx = {obj["id"]: i for i, obj in enumerate(sorted_objs)}
    return id_to_idx, sorted_objs


def xyxy_from_bbox(bbox: List[float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def image_to_gt_arrays(
    img: dict,
    label_to_idx: Dict[str, int],
    predicate_to_idx: Dict[str, int],
    object_labels_mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict], Dict[Union[int, str], int]]:
    id_to_idx, sorted_objs = build_object_index(img["objects"])
    n = len(sorted_objs)
    gt_boxes = np.zeros((n, 4), dtype=np.float32)
    gt_classes = np.zeros((n,), dtype=np.int64)

    for obj in sorted_objs:
        i = id_to_idx[obj["id"]]
        gt_boxes[i] = xyxy_from_bbox(obj["bbox"])
        name = str(obj["class_name"]).strip()
        if name not in label_to_idx:
            raise KeyError(f"未知物体类别 {name!r}（label_to_idx） image_id={img.get('image_id')}")
        gt_classes[i] = label_to_idx[name]

    pred_classes = np.zeros((n,), dtype=np.int64)
    if object_labels_mode == "gt":
        pred_classes[:] = gt_classes
    else:
        for obj in sorted_objs:
            i = id_to_idx[obj["id"]]
            pc = obj.get("pred_class_name", obj.get("predicted_class_name", None))
            if pc is None or str(pc).strip() not in label_to_idx:
                raise KeyError(
                    "object_labels=predicted 时需要每个 object 有合法的 pred_class_name / predicted_class_name；"
                    f"image_id={img.get('image_id')} id={obj.get('id')!r} -> {pc!r}"
                )
            pred_classes[i] = label_to_idx[str(pc).strip()]

    rel_rows: List[Tuple[int, int, str]] = []
    for r in img.get("relations", []):
        sid, oid = r["subject_id"], r["object_id"]
        if sid not in id_to_idx or oid not in id_to_idx:
            continue
        pstr = str(r["predicate"]).strip()
        rel_rows.append((id_to_idx[sid], id_to_idx[oid], pstr))

    rows = []
    for si, oi, pstr in rel_rows:
        if pstr not in predicate_to_idx:
            raise KeyError(f"未知谓词 {pstr!r}（predicate_to_idx） image_id={img.get('image_id')}")
        pi = predicate_to_idx[pstr]
        if pi == 0:
            continue
        rows.append([si, oi, pi])
    if not rows:
        gt_rels = np.zeros((0, 3), dtype=np.int64)
    else:
        gt_rels = np.array(rows, dtype=np.int64)

    return gt_boxes, gt_classes, pred_classes, gt_rels, sorted_objs, id_to_idx


def pair_scores_from_candidates(
    candidates: List[dict],
    predicate_to_idx: Dict[str, int],
    num_predicate_cols: int = 50,
) -> Dict[Tuple[int, int], np.ndarray]:
    acc: Dict[Tuple[int, int], np.ndarray] = {}
    for c in candidates:
        sid, oid = c.get("subject_id"), c.get("object_id")
        if sid is None or oid is None:
            continue
        key = (int(sid), int(oid))
        pred_name = c.get("predicted_predicate", "")
        sim = float(c.get("similarity", 0.0))
        if key not in acc:
            acc[key] = np.full((num_predicate_cols + 1,), -1.0e9, dtype=np.float32)
            acc[key][0] = 0.0
        if pred_name not in predicate_to_idx:
            continue
        pi = predicate_to_idx[pred_name]
        if pi <= 0 or pi > num_predicate_cols:
            continue
        if sim > acc[key][pi]:
            acc[key][pi] = np.float32(sim)
    return acc


def build_pred_relation_arrays(
    n: int,
    sorted_objs: List[dict],
    id_to_idx: Dict[Union[int, str], int],
    pair_scores: Dict[Tuple[int, int], np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    pairs: List[Tuple[int, int]] = []
    for i in range(n):
        for j in range(n):
            if i != j:
                pairs.append((i, j))
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, 51), dtype=np.float32)
    pred_rel_inds = np.array(pairs, dtype=np.int64)
    rel_scores = np.zeros((len(pairs), 51), dtype=np.float32)
    for t, (i, j) in enumerate(pairs):
        oi = sorted_objs[i]["id"]
        oj = sorted_objs[j]["id"]
        vec = pair_scores.get((oi, oj))
        if vec is not None:
            rel_scores[t] = vec
        else:
            rel_scores[t, 0] = 0.0
            rel_scores[t, 1:] = -1.0e9
    return pred_rel_inds, rel_scores


def evaluate_relation_of_one_image(
    local_container: Dict[str, Any],
    global_container: Dict[str, Any],
    evaluator: Dict[str, Any],
) -> None:
    mode = global_container["mode"]
    if len(local_container["gt_rels"]) == 0:
        return
    if mode != "sgdet":
        evaluator["eval_pair_accuracy"].prepare_gtpair(local_container)

    if mode == "predcls":
        local_container["pred_boxes"] = local_container["gt_boxes"]
        local_container["pred_classes"] = local_container["gt_classes"]
        local_container["obj_scores"] = np.ones(local_container["gt_classes"].shape[0], dtype=np.float32)
    elif mode == "sgcls":
        if local_container["gt_boxes"].shape[0] != local_container["pred_boxes"].shape[0]:
            print(
                "Warning: SGCLS GT/pred box count mismatch",
                local_container["gt_boxes"].shape[0],
                local_container["pred_boxes"].shape[0],
            )
    elif mode in ("sgdet", "phrdet"):
        pass
    else:
        raise ValueError("invalid mode")

    if local_container["pred_rel_inds"].shape[0] == 0:
        return

    local_container = evaluator["eval_recall"].calculate_recall(global_container, local_container, mode)
    evaluator["eval_nog_recall"].calculate_recall(global_container, local_container, mode)
    evaluator["eval_pair_accuracy"].calculate_recall(global_container, local_container, mode)
    evaluator["eval_mean_recall"].collect_mean_recall_items(global_container, local_container, mode)
    evaluator["eval_ng_mean_recall"].collect_mean_recall_items(global_container, local_container, mode)


def run_evaluation(
    input_images: List[dict],
    stage3_by_key: Dict[str, List[dict]],
    label_to_idx: Dict[str, int],
    predicate_to_idx: Dict[str, int],
    ind_to_predicates: List[str],
    iou_thres: float,
    object_labels_mode: str,
    skip_missing_stage3: bool,
    sgg_mode: str,
) -> Dict[str, Any]:
    mode = sgg_mode
    if mode not in ("predcls", "sgcls"):
        raise ValueError("sgg_mode 须为 predcls 或 sgcls")
    num_rel_category = max(predicate_to_idx.values()) + 1
    result_dict: Dict[str, Any] = {}
    evaluator = {
        "eval_recall": SGRecall(result_dict),
        "eval_nog_recall": SGNoGraphConstraintRecall(result_dict),
        "eval_pair_accuracy": SGPairAccuracy(result_dict),
        "eval_mean_recall": SGMeanRecall(
            result_dict, num_rel_category, ind_to_predicates, print_detail=True
        ),
        "eval_ng_mean_recall": SGNGMeanRecall(
            result_dict, num_rel_category, ind_to_predicates, print_detail=True
        ),
    }
    for ev in evaluator.values():
        ev.register_container(mode)

    global_container = {
        "result_dict": result_dict,
        "mode": mode,
        "multiple_preds": False,
        "num_rel_category": num_rel_category,
        "iou_thres": iou_thres,
        "attribute_on": False,
        "num_attributes": 0,
    }

    used_images = 0
    skipped_no_gt = 0
    skipped_no_stage3 = 0
    for img in input_images:
        ikey = _norm_image_key(img["image_id"])
        gt_boxes, gt_classes, pred_classes, gt_rels, sorted_objs, id_to_idx = image_to_gt_arrays(
            img, label_to_idx, predicate_to_idx, object_labels_mode
        )
        if gt_rels.shape[0] == 0:
            skipped_no_gt += 1
            continue

        candidates = stage3_by_key.get(ikey)
        if candidates is None:
            candidates = stage3_by_key.get(str(img["image_id"]))
        if candidates is None:
            if skip_missing_stage3:
                skipped_no_stage3 += 1
                continue
            candidates = []
        pair_scores = pair_scores_from_candidates(candidates, predicate_to_idx)
        n = len(sorted_objs)
        pred_rel_inds, rel_scores = build_pred_relation_arrays(n, sorted_objs, id_to_idx, pair_scores)
        obj_scores = np.ones((n,), dtype=np.float32)

        local_container = {
            "gt_rels": gt_rels,
            "gt_boxes": gt_boxes,
            "gt_classes": gt_classes,
            "pred_rel_inds": pred_rel_inds,
            "rel_scores": rel_scores,
            "pred_boxes": gt_boxes.copy(),
            "pred_classes": pred_classes,
            "obj_scores": obj_scores,
        }
        evaluate_relation_of_one_image(local_container, global_container, evaluator)
        used_images += 1

    evaluator["eval_mean_recall"].calculate_mean_recall(mode)
    evaluator["eval_ng_mean_recall"].calculate_mean_recall(mode)

    lines = [
        evaluator["eval_recall"].generate_print_string(mode),
        evaluator["eval_nog_recall"].generate_print_string(mode),
        evaluator["eval_mean_recall"].generate_print_string(mode),
        evaluator["eval_ng_mean_recall"].generate_print_string(mode),
        evaluator["eval_pair_accuracy"].generate_print_string(mode),
    ]
    summary = {
        "sgg_mode": mode,
        "benchmark_alignment": "sgg_eval.py vendored as sgg_eval_benchmark_numpy.py (not relation_test_net.py)",
        "iou_threshold": iou_thres,
        "object_labels": object_labels_mode if mode == "sgcls" else "n/a_predcls_uses_gt",
        "images_evaluated": used_images,
        "images_skipped_no_gt_rels": skipped_no_gt,
        "images_skipped_no_stage3": skipped_no_stage3,
        "metrics_print": "".join(lines),
    }
    for k in (20, 50, 100):
        key = f"{mode}_recall"
        if key in result_dict and k in result_dict[key]:
            summary[f"R@{k}"] = float(np.mean(result_dict[key][k])) if result_dict[key][k] else 0.0
        key_ng = f"{mode}_recall_nogc"
        if key_ng in result_dict and k in result_dict[key_ng]:
            summary[f"ng_R@{k}"] = float(np.mean(result_dict[key_ng][k])) if result_dict[key_ng][k] else 0.0
        key_mr = f"{mode}_mean_recall"
        if key_mr in result_dict and k in result_dict[key_mr]:
            summary[f"mR@{k}"] = float(result_dict[key_mr][k])
        key_nm = f"{mode}_ng_mean_recall"
        if key_nm in result_dict and k in result_dict[key_nm]:
            summary[f"ng_mR@{k}"] = float(result_dict[key_nm][k])
    hit_key = f"{mode}_accuracy_hit"
    cnt_key = f"{mode}_accuracy_count"
    if hit_key in result_dict:
        for k in (20, 50, 100):
            h = result_dict[hit_key][k]
            c = result_dict[cnt_key][k]
            if len(h) and len(c) and float(np.mean(c)) > 0:
                summary[f"A@{k}"] = float(np.mean(h)) / float(np.mean(c))

    return {"summary": summary, "result_dict_raw_keys": list(result_dict.keys())}


def load_stage3_candidates(path: str) -> Dict[str, List[dict]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "per_image_all_candidates" not in data:
        raise KeyError("stage3_result 中缺少 per_image_all_candidates")
    raw = data["per_image_all_candidates"]
    out: Dict[str, List[dict]] = {}
    for k, v in raw.items():
        out[_norm_image_key(k)] = v
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PredCls / SGCLS 测评（与 Scene-Graph-Benchmark sgg_eval 一致，见脚本头说明）"
    )
    p.add_argument(
        "--mode",
        type=str,
        choices=("predcls", "sgcls"),
        default="sgcls",
        help="predcls=GT框+GT类评关系；sgcls=GT框+可选预测类（与此前仅 SGCLS 脚本行为一致）",
    )
    p.add_argument("--input_file", type=str, required=True, help="与 Stage3 相同的 GT JSON 列表")
    p.add_argument("--stage3_result", type=str, required=True, help="Stage3 输出 JSON（含 per_image_all_candidates）")
    p.add_argument(
        "--vg_dict",
        type=str,
        default="/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/VG-SGG-dicts-with-attri.json",
        help="含 label_to_idx / predicate_to_idx 的 VG 字典",
    )
    p.add_argument("--iou_threshold", type=float, default=0.5)
    p.add_argument(
        "--fill_empty_when_no_stage3",
        action="store_true",
        help="input 中有图但 stage3 JSON 无该 image_id 时仍用空候选参评（默认跳过这些图）",
    )
    p.add_argument(
        "--object_labels",
        type=str,
        choices=("gt", "predicted"),
        default="gt",
        help="仅 sgcls：物体类别 gt 或 predicted（predcls 固定用 GT 类，此参数无效）",
    )
    p.add_argument("--output_json", type=str, default=None, help="可选，保存 summary 的 JSON 路径")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "predcls" and args.object_labels != "gt":
        print("提示: --mode predcls 下始终使用 GT 物体类别，已忽略 --object_labels。")
    obj_mode = "gt" if args.mode == "predcls" else args.object_labels

    with open(args.input_file, "r", encoding="utf-8") as f:
        input_images = json.load(f)
    if not isinstance(input_images, list):
        raise ValueError("input_file 应为 JSON 数组")

    label_to_idx, predicate_to_idx, ind_to_predicates = load_vg_dicts(args.vg_dict)
    stage3_by_key = load_stage3_candidates(args.stage3_result)

    out = run_evaluation(
        input_images,
        stage3_by_key,
        label_to_idx,
        predicate_to_idx,
        ind_to_predicates,
        args.iou_threshold,
        obj_mode,
        skip_missing_stage3=not args.fill_empty_when_no_stage3,
        sgg_mode=args.mode,
    )
    print(out["summary"]["metrics_print"])
    print(
        f"\n[summary] images_evaluated={out['summary']['images_evaluated']} "
        f"skipped_no_gt_rels={out['summary']['images_skipped_no_gt_rels']} "
        f"skipped_no_stage3={out['summary']['images_skipped_no_stage3']}"
    )
    for k, v in out["summary"].items():
        if k not in (
            "metrics_print",
            "images_evaluated",
            "images_skipped_no_gt_rels",
            "images_skipped_no_stage3",
            "sgg_mode",
        ):
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)) or ".", exist_ok=True)
        to_save = {k: v for k, v in out["summary"].items() if k != "metrics_print"}
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(to_save, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
