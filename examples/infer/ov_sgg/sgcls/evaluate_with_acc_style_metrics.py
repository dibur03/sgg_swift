#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用 ACC / sgg_metrics.py 中与 RAHP 一致的公式，对「stage0 物体 + stage3 关系」打分。

与 sgcls_evaluator.py 的区别：
  - 这里 **R@K / ng-R@K** 使用 ACC 的 SGRecall / SGNoGraphConstraintRecall：
    - GC：每个 pair 对 rel_scores[:,1:51] 做 argmax 得谓词
    - ng：排序空间为 obj_score[s]*obj_score[o] * rel_scores[:,j]（与 ACC 一致）
  - 需 VG 字典将 类名/谓词名 → 与 ACC 一致的整数下标

依赖：numpy；需将 ACC 仓库加入 PYTHONPATH（默认尝试本机路径）。

用法：
  export PYTHONPATH=/public/home/xiaojw2025/ACC:$PYTHONPATH
  python evaluate_with_acc_style_metrics.py   # 使用下方默认路径（与 sgcls_evaluator 一致）

  # 或显式指定：
  python evaluate_with_acc_style_metrics.py \\
    --test_json /path/to/test_2000_images.json \\
    --dict_json /path/to/VG-SGG-dicts-with-attri.json \\
    --stage0 /path/to/stage0_acc_object_class_results.json \\
    --stage3 /path/to/stage3_xxx.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np

# ---------- 复用 sgcls_evaluator 的数据加载 ----------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from sgcls_evaluator import (  # noqa: E402
    DATASET_DIR,
    DEFAULT_INPUT_FILE,
    DEFAULT_OBJ_FILE,
    DEFAULT_REL_FILE,
    load_json,
    load_relation_predictions,
)

# 与 RAHP 数据布局一致：VG 类别/谓词字典（ACC 评测用）
DEFAULT_DICT_JSON = os.path.join(DATASET_DIR, "VG-SGG-dicts-with-attri.json")


def _ensure_acc_path(acc_root: str) -> None:
    if acc_root and acc_root not in sys.path:
        sys.path.insert(0, acc_root)


def load_vg_dict(dict_path: str) -> Tuple[Dict[str, int], Dict[str, int], List[str], List[str]]:
    with open(dict_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    if "__background__" not in info["label_to_idx"]:
        info["label_to_idx"]["__background__"] = 0
    if "__background__" not in info["predicate_to_idx"]:
        info["predicate_to_idx"]["__background__"] = 0
    label_to_idx = info["label_to_idx"]
    predicate_to_idx = info["predicate_to_idx"]
    ind_to_classes = sorted(label_to_idx, key=lambda k: label_to_idx[k])
    ind_to_predicates = sorted(predicate_to_idx, key=lambda k: predicate_to_idx[k])
    return label_to_idx, predicate_to_idx, ind_to_classes, ind_to_predicates


def class_name_to_idx(name: str, label_to_idx: Dict[str, int]) -> int:
    key = str(name).strip().lower()
    if key not in label_to_idx:
        # 常见 VG 写法：与 GT 一致时可再对齐
        if key.replace(" ", "_") in label_to_idx:
            return label_to_idx[key.replace(" ", "_")]
    return int(label_to_idx.get(key, 0))


def pred_name_to_idx(name: str, predicate_to_idx: Dict[str, int]) -> int:
    key = str(name).strip().lower()
    return int(predicate_to_idx.get(key, 0))


def build_rel_scores_51(
    pred_list: List[Dict[str, Any]],
    predicate_to_idx: Dict[str, int],
    num_pred: int = 51,
) -> np.ndarray:
    """一行 51 维：第 0 列为 background，1..50 为谓词（与 ACC rel_scores 对齐）。"""
    row = np.zeros(num_pred, dtype=np.float64)
    row[0] = 1e-6
    best = {}
    for p in pred_list:
        pname = str(p.get("predicate", "")).strip().lower()
        sim = float(p.get("similarity", 0.0))
        pid = pred_name_to_idx(pname, predicate_to_idx)
        if pid <= 0:
            continue
        if pid >= num_pred:
            continue
        if pid not in best or sim > best[pid]:
            best[pid] = sim
    for pid, sim in best.items():
        row[pid] = sim
    return row


def index_predictions_by_image(stage0_preds: List[dict]) -> Dict[str, Dict[str, dict]]:
    """image_id -> obj_id(str) -> row"""
    by_img: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for p in stage0_preds:
        iid = str(p.get("image_id", ""))
        oid = str(p.get("obj_id", ""))
        if "_" in oid:
            oid = oid.rsplit("_", 1)[-1]
        by_img[iid][oid] = p
    return dict(by_img)


def one_image_to_local_container(
    img_id: str,
    img_record: dict,
    label_to_idx: Dict[str, int],
    predicate_to_idx: Dict[str, int],
    stage0_by_obj: Dict[str, dict],
    pair_predictions: Dict[Tuple[str, str, str], List[dict]],
) -> Tuple[dict, dict]:
    """
    构造 ACC evaluate_relation_of_one_image 所需的 local_container（numpy）。
    SGCLS：pred_boxes = gt_boxes，pred_classes / obj_scores 来自 stage0 Top-1。
    """
    objects = sorted(img_record.get("objects", []), key=lambda o: int(o["id"]))
    if not objects:
        return None, None

    id_to_idx = {str(o["id"]): j for j, o in enumerate(objects)}
    n = len(objects)
    gt_boxes = np.array(
        [[float(x) for x in o["bbox"]] for o in objects],
        dtype=np.float64,
    )
    gt_classes = np.array(
        [class_name_to_idx(o.get("class_name", ""), label_to_idx) for o in objects],
        dtype=np.int64,
    )

    pred_boxes = gt_boxes.copy()
    pred_classes = np.zeros(n, dtype=np.int64)
    obj_scores = np.ones(n, dtype=np.float64)

    for o in objects:
        oid = str(o["id"])
        j = id_to_idx[oid]
        row = stage0_by_obj.get(oid) or stage0_by_obj.get(f"{img_id}_{oid}")
        if row is None:
            # 尝试复合 key 在 stage0 里
            continue
        pc = str(row.get("pred_class", "")).strip().lower()
        pred_classes[j] = class_name_to_idx(pc, label_to_idx)
        sd = row.get("score_dict") or {}
        if pc in sd:
            obj_scores[j] = float(sd[pc])
        elif sd:
            obj_scores[j] = float(max(sd.values()))
        else:
            obj_scores[j] = 1.0

    # GT 关系 -> (si, oi, pred_idx)
    gt_rels_list = []
    for rel in img_record.get("relations", []):
        sid = str(rel.get("subject_id", ""))
        oid = str(rel.get("object_id", ""))
        if sid not in id_to_idx or oid not in id_to_idx:
            continue
        pred_str = str(rel.get("predicate", "")).strip().lower()
        pid = pred_name_to_idx(pred_str, predicate_to_idx)
        if pid <= 0:
            continue
        gt_rels_list.append([id_to_idx[sid], id_to_idx[oid], pid])
    if not gt_rels_list:
        return None, None
    gt_rels = np.array(gt_rels_list, dtype=np.int64)

    # 预测关系：所有在 stage3 中出现的 pair
    rel_inds = []
    rel_rows = []
    for (iid, sid, oid), plist in pair_predictions.items():
        if str(iid) != str(img_id):
            continue
        if sid not in id_to_idx or oid not in id_to_idx:
            continue
        rel_inds.append([id_to_idx[sid], id_to_idx[oid]])
        rel_rows.append(build_rel_scores_51(plist, predicate_to_idx))
    if not rel_inds:
        return None, None

    pred_rel_inds = np.array(rel_inds, dtype=np.int64)
    rel_scores = np.stack(rel_rows, axis=0)

    local_container = {
        "gt_rels": gt_rels,
        "gt_boxes": gt_boxes,
        "gt_classes": gt_classes,
        "pred_rel_inds": pred_rel_inds,
        "rel_scores": rel_scores,
        "pred_boxes": pred_boxes,
        "pred_classes": pred_classes,
        "obj_scores": obj_scores,
    }
    meta = {"image_id": img_id, "n_obj": n, "n_pairs_pred": len(rel_inds)}
    return local_container, meta


def main() -> None:
    ap = argparse.ArgumentParser(
        description="ACC 风格 R@K / ng-R@K（stage0+stage3）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--test_json",
        type=str,
        default=DEFAULT_INPUT_FILE,
        help="测试集 JSON（含 objects / relations）",
    )
    ap.add_argument(
        "--dict_json",
        type=str,
        default=DEFAULT_DICT_JSON,
        help="VG-SGG-dicts*.json（label_to_idx / predicate_to_idx）",
    )
    ap.add_argument(
        "--stage0",
        type=str,
        default=DEFAULT_OBJ_FILE,
        help="stage0_object_class_results.json",
    )
    ap.add_argument(
        "--stage3",
        type=str,
        default=DEFAULT_REL_FILE,
        help="stage3 关系预测 JSON（per_image_all_candidates / per_image_candidates）",
    )
    ap.add_argument(
        "--acc_root",
        type=str,
        default="/public/home/xiaojw2025/ACC",
        help="ACC 仓库根目录（导入 datasets.sgg_metrics）",
    )
    ap.add_argument("--iou_thres", type=float, default=0.5)
    args = ap.parse_args()

    for p, label in (
        (args.test_json, "test_json"),
        (args.dict_json, "dict_json"),
        (args.stage0, "stage0"),
        (args.stage3, "stage3"),
    ):
        if not os.path.isfile(p):
            print(f"[警告] 默认/指定路径不存在: {label}={p}")

    _ensure_acc_path(args.acc_root)
    try:
        from datasets.sgg_metrics import SGNoGraphConstraintRecall, SGRecall
    except ImportError as e:
        print(
            "无法导入 ACC 的 datasets.sgg_metrics。请设置:\n"
            f"  export PYTHONPATH={args.acc_root}:$PYTHONPATH\n"
            f"错误: {e}"
        )
        sys.exit(1)

    label_to_idx, predicate_to_idx, _, _ = load_vg_dict(args.dict_json)
    with open(args.test_json, "r", encoding="utf-8") as f:
        test_list = json.load(f)

    data = load_json(args.stage0)
    stage0_preds = data.get("predictions", [])
    by_img_obj = index_predictions_by_image(stage0_preds)
    pair_predictions = load_relation_predictions(args.stage3)

    mode = "sgcls"
    result_dict: Dict[str, Any] = {}
    eval_gc = SGRecall(result_dict)
    eval_gc.register_container(mode)
    eval_ng = SGNoGraphConstraintRecall(result_dict)
    eval_ng.register_container(mode)

    global_container = {
        "iou_thres": args.iou_thres,
        "zeroshot_triplet": np.zeros((0, 3), dtype=np.int64),
        "multiple_preds": False,
    }

    used = 0
    skipped = 0
    for rec in test_list:
        img_id = str(rec["image_id"])
        s0 = by_img_obj.get(img_id, {})
        lc, _ = one_image_to_local_container(
            img_id, rec, label_to_idx, predicate_to_idx, s0, pair_predictions
        )
        if lc is None:
            skipped += 1
            continue
        eval_gc.calculate_recall(global_container, lc, mode)
        eval_ng.calculate_recall(global_container, lc, mode)
        used += 1

    print(f"已评测图像: {used}，跳过（无 GT 关系或无预测 pair）: {skipped}")
    print(eval_gc.generate_print_string(mode))
    print(eval_ng.generate_print_string(mode))

    # 简要字典结果
    out = {
        "num_images": used,
        "mode": mode,
        "recall_gc": {k: float(np.mean(v)) for k, v in result_dict[f"{mode}_recall"].items()},
        "recall_nogc": {k: float(np.mean(v)) for k, v in result_dict[f"{mode}_recall_nogc"].items()},
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
