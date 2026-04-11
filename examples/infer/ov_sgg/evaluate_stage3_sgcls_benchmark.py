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

结果 summary / 终端在官方 R@mR 之外，附带 **base / novel / all** 的 Recall@K 与 Mean Recall@K（谓词划分与 `sgcls/sgcls_evaluator.py` 一致）。

示例：
  # 使用下方默认路径（与 evaluate_stage3_ovsgg / predict_scene_graph_recall_stage3 对齐）
  python evaluate_stage3_sgcls_benchmark.py --mode predcls

  python evaluate_stage3_sgcls_benchmark.py --mode sgcls \\
    --input_file /path/to/test.json --stage3_result /path/to/stage3.json

  # SGCLS + Stage0 物体分类结果（如 ACC 导出的 *_acc_object_class_results.json）
  python evaluate_stage3_sgcls_benchmark.py --mode sgcls --object_labels predicted \\
    --object_pred_json /path/to/stage0_5000_acc_object_class_results.json
"""

from __future__ import annotations

# ========== 默认路径（与 evaluate_stage3_ovsgg.py / predict_scene_graph_recall_stage3.py 对齐）==========
_DATASET_DIR = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150"
_STAGE3_DATA_DIR = "/public/home/xiaojw2025/Data/stage3"
# 与 Stage3 --input_file 一致的 VG 测试集
DEFAULT_INPUT_FILE = f"{_DATASET_DIR}/test_5000_images.json"
# Scene-Graph-Benchmark 风格 VG 词表（label_to_idx / predicate_to_idx）
DEFAULT_VG_DICT = f"{_DATASET_DIR}/VG-SGG-dicts-with-attri.json"
# Stage3 输出 JSON（须含 per_image_all_candidates）；与 evaluate_stage3_ovsgg DEFAULT_STAGE3_FILE 同步
DEFAULT_STAGE3_RESULT = f"/public/home/xiaojw2025/Data/stage3/grpo_5000_alltop1_v2_level_v13_sgcls.json"
# 本脚本 summary 默认写出路径（每次运行覆盖）
DEFAULT_OUTPUT_JSON = f"{_STAGE3_DATA_DIR}/evaluate_stage3_sgcls_benchmark_summary.json"

import argparse
import json
import os
import sys
from functools import reduce
from typing import Any, Dict, List, Optional, Tuple, Union

# (image_id, object_id) -> 预测类名（与 label_to_idx 键一致）
ObjectPredMap = Dict[Tuple[int, int], str]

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

# 谓词 base / novel 划分（与 sgcls/sgcls_evaluator.py、evaluate_with_gt 一致）
PREDICATE_CATEGORY_MAPPING: Dict[str, str] = {
    "above": "base",
    "across": "novel",
    "against": "base",
    "along": "novel",
    "and": "novel",
    "at": "base",
    "attached to": "base",
    "behind": "base",
    "belonging to": "base",
    "between": "base",
    "carrying": "base",
    "covered in": "base",
    "covering": "base",
    "eating": "novel",
    "flying in": "novel",
    "for": "base",
    "from": "base",
    "growing on": "novel",
    "hanging from": "base",
    "has": "base",
    "holding": "base",
    "in": "base",
    "in front of": "base",
    "laying on": "novel",
    "looking at": "base",
    "lying on": "novel",
    "made of": "base",
    "mounted on": "novel",
    "near": "base",
    "of": "base",
    "on": "base",
    "on back of": "novel",
    "over": "base",
    "painted on": "novel",
    "parked on": "base",
    "part of": "novel",
    "playing": "base",
    "riding": "base",
    "says": "novel",
    "sitting on": "base",
    "standing on": "base",
    "to": "base",
    "under": "base",
    "using": "novel",
    "walking in": "novel",
    "walking on": "base",
    "watching": "base",
    "wearing": "base",
    "wears": "base",
    "with": "base",
}


def _predicate_name_is_novel(name: str) -> bool:
    return PREDICATE_CATEGORY_MAPPING.get(str(name).strip(), "base") == "novel"


def _per_image_recall_by_split(
    pred_to_gt: List[List[int]],
    gt_rels: np.ndarray,
    ind_to_predicates: List[str],
    ks: Tuple[int, ...] = (20, 50, 100),
) -> Dict[int, Dict[str, Optional[float]]]:
    """与 SGRecall 相同 pred_to_gt[:k] 规则，按 GT 谓词拆 all / base / novel 的 recall（单张图）。"""
    n_gt = int(gt_rels.shape[0])
    if n_gt == 0:
        return {}
    base_rows: set = set()
    novel_rows: set = set()
    for idx in range(n_gt):
        pi = int(gt_rels[idx, 2])
        pname = ind_to_predicates[pi] if 0 <= pi < len(ind_to_predicates) else ""
        if _predicate_name_is_novel(pname):
            novel_rows.add(idx)
        else:
            base_rows.add(idx)
    n_p = len(pred_to_gt)
    out: Dict[int, Dict[str, Optional[float]]] = {}
    for k in ks:
        use = pred_to_gt[: min(k, n_p)] if n_p else []
        if not use:
            matched: set = set()
        else:
            arr = reduce(np.union1d, use)
            matched = {int(x) for x in np.atleast_1d(arr).ravel()}
        out[k] = {
            "all": len(matched) / n_gt,
            "base": (len(matched & base_rows) / len(base_rows)) if base_rows else None,
            "novel": (len(matched & novel_rows) / len(novel_rows)) if novel_rows else None,
        }
    return out


def _append_split_lists(
    per_img: Dict[int, Dict[str, Optional[float]]],
    acc: Dict[int, Dict[str, List[float]]],
) -> None:
    for k, parts in per_img.items():
        acc[k]["all"].append(float(parts["all"]))
        if parts["base"] is not None:
            acc[k]["base"].append(float(parts["base"]))
        if parts["novel"] is not None:
            acc[k]["novel"].append(float(parts["novel"]))


def _mean_list(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def _mean_optional(xs: List[float]) -> Optional[float]:
    return float(np.mean(xs)) if xs else None


def _fmt_recall_split(v: Optional[float]) -> str:
    return f"{v:.4f}" if v is not None else "n/a"


def _split_mean_recall_from_collect(
    result_dict: Dict[str, Any],
    mode: str,
    ind_to_predicates: List[str],
    k: int,
    ng: bool = False,
) -> Dict[str, float]:
    """在官方 mR 的 per-predicate collect 上按 base/novel 对谓词维再求平均。"""
    if ng:
        coll_key = f"{mode}_ng_mean_recall_collect"
        all_key = f"{mode}_ng_mean_recall"
    else:
        coll_key = f"{mode}_mean_recall_collect"
        all_key = f"{mode}_mean_recall"
    if coll_key not in result_dict or k not in result_dict[coll_key]:
        return {"all": 0.0, "base": 0.0, "novel": 0.0}
    coll = result_dict[coll_key][k]
    base_vals: List[float] = []
    novel_vals: List[float] = []
    for idx in range(1, len(coll)):
        name = ind_to_predicates[idx] if idx < len(ind_to_predicates) else ""
        c = coll[idx]
        v = 0.0 if len(c) == 0 else float(np.mean(c))
        if _predicate_name_is_novel(name):
            novel_vals.append(v)
        else:
            base_vals.append(v)
    m_all = float(result_dict[all_key][k]) if all_key in result_dict and k in result_dict[all_key] else 0.0
    return {
        "all": m_all,
        "base": float(np.mean(base_vals)) if base_vals else 0.0,
        "novel": float(np.mean(novel_vals)) if novel_vals else 0.0,
    }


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


def load_object_pred_map_from_stage0_json(path: str) -> ObjectPredMap:
    """
    读取 Stage0 / ACC 等导出的物体分类 JSON：
      { "summary": {...}, "predictions": [ { "obj_id": "2343729_0", "image_id": 2343729,
        "pred_class": "windshield", ... }, ... ] }
    将 pred_class 映射到 (image_id, object_id)；object_id 取自 obj_id 中下划线后的整数。
    """
    with open(path, "r", encoding="utf-8") as f:
        root = json.load(f)
    preds = root.get("predictions")
    if not isinstance(preds, list):
        raise ValueError(f"object_pred_json 需含列表字段 predictions: {path!r}")
    out: ObjectPredMap = {}
    for row in preds:
        if not isinstance(row, dict):
            continue
        iid = row.get("image_id")
        pid = row.get("pred_class")
        oid_raw = row.get("obj_id")
        if iid is None or pid is None or oid_raw is None:
            continue
        s = str(oid_raw)
        if "_" not in s:
            continue
        _, tail = s.rsplit("_", 1)
        try:
            oid = int(tail)
        except ValueError:
            continue
        out[(int(iid), oid)] = str(pid).strip()
    if not out:
        raise ValueError(f"object_pred_json 未解析到任何 (image_id, obj_id) 预测: {path!r}")
    return out


def merge_pred_class_names_from_map(input_images: List[dict], pred_map: ObjectPredMap) -> Tuple[int, int]:
    """在每个 object 上写入 pred_class_name（若 pred_map 有对应项）。返回 (写入条数, 总 object 数)。"""
    n_obj = 0
    n_merged = 0
    for img in input_images:
        iid = img.get("image_id")
        if iid is None:
            continue
        iid_i = int(iid)
        for obj in img.get("objects", []):
            n_obj += 1
            oid = obj.get("id")
            if oid is None:
                continue
            pc = pred_map.get((iid_i, int(oid)))
            if pc is not None:
                obj["pred_class_name"] = pc
                n_merged += 1
    return n_merged, n_obj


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
) -> Optional[Dict[str, Any]]:
    mode = global_container["mode"]
    if len(local_container["gt_rels"]) == 0:
        return None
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
        return None

    local_container = evaluator["eval_recall"].calculate_recall(global_container, local_container, mode)
    evaluator["eval_nog_recall"].calculate_recall(global_container, local_container, mode)
    evaluator["eval_pair_accuracy"].calculate_recall(global_container, local_container, mode)
    evaluator["eval_mean_recall"].collect_mean_recall_items(global_container, local_container, mode)
    evaluator["eval_ng_mean_recall"].collect_mean_recall_items(global_container, local_container, mode)
    return local_container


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
    split_gc: Dict[int, Dict[str, List[float]]] = {
        20: {"all": [], "base": [], "novel": []},
        50: {"all": [], "base": [], "novel": []},
        100: {"all": [], "base": [], "novel": []},
    }
    split_ng: Dict[int, Dict[str, List[float]]] = {
        20: {"all": [], "base": [], "novel": []},
        50: {"all": [], "base": [], "novel": []},
        100: {"all": [], "base": [], "novel": []},
    }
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
        lc = evaluate_relation_of_one_image(local_container, global_container, evaluator)
        if lc is not None:
            ptg = lc.get("pred_to_gt")
            if ptg is not None:
                _append_split_lists(
                    _per_image_recall_by_split(ptg, gt_rels, ind_to_predicates),
                    split_gc,
                )
            nptg = lc.get("nogc_pred_to_gt")
            if nptg is not None:
                _append_split_lists(
                    _per_image_recall_by_split(nptg, gt_rels, ind_to_predicates),
                    split_ng,
                )
        used_images += 1

    evaluator["eval_mean_recall"].calculate_mean_recall(mode)
    evaluator["eval_ng_mean_recall"].calculate_mean_recall(mode)

    split_print: List[str] = [
        "\n----------------------- Recall @K: all / base / novel (谓词划分同 sgcls_evaluator) ------------------------\n",
        "  (base/novel 为「含该类型 GT 关系」的图上取平均；无该类 GT 的图不参与该列平均)\n",
    ]
    for k in (20, 50, 100):
        split_print.append(
            f"  [GC]    R@{k:3d}  all={_fmt_recall_split(_mean_optional(split_gc[k]['all']))}  "
            f"base={_fmt_recall_split(_mean_optional(split_gc[k]['base']))}  "
            f"novel={_fmt_recall_split(_mean_optional(split_gc[k]['novel']))}\n"
        )
    split_print.append(
        "\n----------------------- ng-Recall @K: all / base / novel ------------------------\n"
    )
    for k in (20, 50, 100):
        split_print.append(
            f"  [NoGC]  R@{k:3d}  all={_fmt_recall_split(_mean_optional(split_ng[k]['all']))}  "
            f"base={_fmt_recall_split(_mean_optional(split_ng[k]['base']))}  "
            f"novel={_fmt_recall_split(_mean_optional(split_ng[k]['novel']))}\n"
        )
    split_print.append("\n----------------------- Mean Recall @K: all / base / novel ------------------------\n")
    for k in (20, 50, 100):
        mr = _split_mean_recall_from_collect(result_dict, mode, ind_to_predicates, k, ng=False)
        mr_ng = _split_mean_recall_from_collect(result_dict, mode, ind_to_predicates, k, ng=True)
        split_print.append(
            f"  [GC]    mR@{k:3d}  all={mr['all']:.4f}  base={mr['base']:.4f}  novel={mr['novel']:.4f}\n"
        )
        split_print.append(
            f"  [NoGC]  mR@{k:3d}  all={mr_ng['all']:.4f}  base={mr_ng['base']:.4f}  novel={mr_ng['novel']:.4f}\n"
        )
    split_print.append("--------------------------------------------------------\n")

    recall_at_k_split: Dict[str, Any] = {
        "graph_constraint": {
            str(k): {
                "R_all": _mean_optional(split_gc[k]["all"]),
                "R_base": _mean_optional(split_gc[k]["base"]),
                "R_novel": _mean_optional(split_gc[k]["novel"]),
                "num_images_all": len(split_gc[k]["all"]),
                "num_images_base_avg": len(split_gc[k]["base"]),
                "num_images_novel_avg": len(split_gc[k]["novel"]),
            }
            for k in (20, 50, 100)
        },
        "no_graph_constraint": {
            str(k): {
                "R_all": _mean_optional(split_ng[k]["all"]),
                "R_base": _mean_optional(split_ng[k]["base"]),
                "R_novel": _mean_optional(split_ng[k]["novel"]),
                "num_images_all": len(split_ng[k]["all"]),
                "num_images_base_avg": len(split_ng[k]["base"]),
                "num_images_novel_avg": len(split_ng[k]["novel"]),
            }
            for k in (20, 50, 100)
        },
    }
    mean_recall_at_k_split: Dict[str, Any] = {
        "graph_constraint": {
            str(k): _split_mean_recall_from_collect(result_dict, mode, ind_to_predicates, k, ng=False)
            for k in (20, 50, 100)
        },
        "no_graph_constraint": {
            str(k): _split_mean_recall_from_collect(result_dict, mode, ind_to_predicates, k, ng=True)
            for k in (20, 50, 100)
        },
    }

    lines = [
        evaluator["eval_recall"].generate_print_string(mode),
        evaluator["eval_nog_recall"].generate_print_string(mode),
        evaluator["eval_mean_recall"].generate_print_string(mode),
        evaluator["eval_ng_mean_recall"].generate_print_string(mode),
        evaluator["eval_pair_accuracy"].generate_print_string(mode),
        *split_print,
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
        "recall_at_k_split_base_novel": recall_at_k_split,
        "mean_recall_at_k_split_base_novel": mean_recall_at_k_split,
        "predicate_split_note": "base/novel 谓词表与 sgcls/sgcls_evaluator.PREDICATE_CATEGORY_MAPPING 一致",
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
    p.add_argument(
        "--input_file",
        type=str,
        default=DEFAULT_INPUT_FILE,
        help=f"与 Stage3 相同的 GT JSON 列表（默认: {DEFAULT_INPUT_FILE}）",
    )
    p.add_argument(
        "--stage3_result",
        type=str,
        default=DEFAULT_STAGE3_RESULT,
        help=f"Stage3 输出 JSON（含 per_image_all_candidates）（默认: {DEFAULT_STAGE3_RESULT}）",
    )
    p.add_argument(
        "--vg_dict",
        type=str,
        default=DEFAULT_VG_DICT,
        help=f"含 label_to_idx / predicate_to_idx 的 VG 字典（默认: {DEFAULT_VG_DICT}）",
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
        default="predicted",
        help="仅 sgcls：物体类别 gt 或 predicted（predcls 固定用 GT 类，此参数无效）",
    )
    p.add_argument(
        "--object_pred_json",
        type=str,
        default="/public/home/xiaojw2025/Data/sgcls_results/stage0_5000_acc_object_class_results.json",
        help=(
            "可选：Stage0 物体分类结果 JSON（含 predictions[].obj_id / image_id / pred_class），"
            "合并为各 object 的 pred_class_name；须配合 --mode sgcls --object_labels predicted"
        ),
    )
    p.add_argument(
        "--output_json",
        type=str,
        default=DEFAULT_OUTPUT_JSON,
        help=f"保存 summary 的 JSON 路径；传 none 或空字符串则不落盘（默认: {DEFAULT_OUTPUT_JSON}）",
    )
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

    opj = (args.object_pred_json or "").strip()
    if opj:
        pred_map = load_object_pred_map_from_stage0_json(opj)
        merged, total_o = merge_pred_class_names_from_map(input_images, pred_map)
        print(
            f"[object_pred_json] 已合并 pred_class_name: {merged}/{total_o} 个 object "
            f"（映射表条目 {len(pred_map)}）"
        )
        if args.mode == "sgcls" and args.object_labels == "gt":
            print(
                "提示: 当前 --object_labels gt，合并的预测类不会参与评测；"
                "若要用 Stage0 物体结果请设 --object_labels predicted。"
            )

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
            "recall_at_k_split_base_novel",
            "mean_recall_at_k_split_base_novel",
            "predicate_split_note",
        ):
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")

    out_path = (args.output_json or "").strip()
    if out_path and out_path.lower() not in ("none", "null"):
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        to_save = {k: v for k, v in out["summary"].items() if k != "metrics_print"}
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(to_save, f, indent=2, ensure_ascii=False)
        print(f"\n已写入 summary: {out_path}")


if __name__ == "__main__":
    main()
