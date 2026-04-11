#!/usr/bin/env python3
"""
Stage3 输出（PredCls / OV-SGG）标准评测：Recall@K 与 Mean Recall@K（All / Base / Novel）。

**评测口径与 RAHP / ACC 的 SGRecall (predcls) 对齐**：
- 匹配维度为 **类别级三元组 (subject_class, predicate, object_class)**，
  而非实例 id；与 Neural Motifs / RAHP `_compute_pred_matches` predcls 等价
  （predcls 下框全为 GT，IoU 恒 1.0，仅比三元组类别）。
- 每个 (subject_id, object_id) **先在 50 个谓词中取 similarity 最高者**作为该 pair 的唯一预测，
  再按该 **pair-level 最高分** 全局排序，取 Top-K 个 pair 预测计算 Recall@K / Mean Recall@K。
- Base / Novel 按 GT 谓词在 VG150 上的划分统计（与 sgcls_evaluator / evaluate_with_gt 一致）。

输入：Stage3 保存的 JSON（需含 `per_image_all_candidates`；若无则尝试 `per_image_top100_candidates`，
但后者可能不完整，建议用完整 Stage3 输出）。
支持 **轻量输出**（`summary.save_format == "lite"`）：`per_image_all_candidates` 内每 pair 仅一行
（已为 pair 内 argmax），与本脚本 `collapse_per_pair_top1` 结果一致，评测等价。

用法:
  python evaluate_stage3_ovsgg.py
  python evaluate_stage3_ovsgg.py --stage3_file /path/to/stage3.json --k 50 100
  python evaluate_stage3_ovsgg.py --gt_file /path/to/test.json
  python evaluate_stage3_ovsgg.py --use_stage3_gt   # 仅用 stage3 JSON 内 all_relations 作 GT
  python evaluate_stage3_ovsgg.py --no_per_predicate   # 不打印逐谓词表
  python evaluate_stage3_ovsgg.py --per_predicate_sort alpha   # 按谓词名字排序
"""

from __future__ import annotations
import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple, Union

# 与 sgcls_evaluator / evaluate_with_gt 一致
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

NUM_PREDICATES = len(PREDICATE_CATEGORY_MAPPING)
ALL_PREDICATE_NAMES = sorted(PREDICATE_CATEGORY_MAPPING.keys())

# ========== 默认路径（与 predict_scene_graph_recall_stage3.py 中 INPUT_FILE / OUTPUT_FILE 对齐）==========
DATASET_DIR = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150"
STAGE3_DATA_DIR = "/public/home/xiaojw2025/Data/stage3"
# /public/home/xiaojw2025/Data/stage3/qwen3vl_qwen3vlemb_4b_5000_alltop1_v2_family.json
# Stage3 推理结果 JSON（需含 per_image_all_candidates）
DEFAULT_STAGE3_FILE = f"/public/home/xiaojw2025/Data/stage3/grpo_4b_5000_alltop1_v2_level_v13.json"
# 与 Stage3 --input_file 一致的 VG 测试集，用于 GT 三元组
DEFAULT_GT_FILE = f"{DATASET_DIR}/test_5000_images.json"
# 评测指标写出路径（默认每次运行覆盖写入）
DEFAULT_OUTPUT_JSON = f"{STAGE3_DATA_DIR}/evaluate_ovsgg_pair_top1_metrics.json"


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


def _norm_image_id(v: Any) -> Any:
    """
    统一 image_id：JSON 里 per_image_* 的外层 key 经 json.load 后常为 str，
    而 VG 测试集里 image_id 常为 int，不对齐会导致按图取不到候选、Recall 全 0。
    """
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        s = v.strip()
        if s.isdigit():
            return int(s)
        if s.startswith("-") and s[1:].isdigit():
            return int(s)
        return s
    return v


def _norm_predicate_label(p: Any) -> str:
    if p is None:
        return ""
    return str(p).strip()


def normalize_per_image_map(
    raw: Dict[Any, List[Dict[str, Any]]],
) -> Dict[Any, List[Dict[str, Any]]]:
    """将 per_image_* 字典的 key 规范为 _norm_image_id，避免 str/int 分裂为两张图。"""
    out: Dict[Any, List[Dict[str, Any]]] = {}
    for k, v in raw.items():
        nk = _norm_image_id(k)
        if nk in out:
            out[nk].extend(v)
        else:
            out[nk] = list(v)
    return out


def _pair_key(c: Dict[str, Any]) -> Tuple[str, Any, Any]:
    sid = _norm_id(c.get("subject_id"))
    oid = _norm_id(c.get("object_id"))
    if sid is not None and oid is not None:
        return ("id", sid, oid)
    return ("name", c.get("subject", ""), c.get("object", ""))


def collapse_per_pair_top1(
    candidates: List[Dict[str, Any]],
    exclude_no_relation: bool = True,
) -> List[Dict[str, Any]]:
    """
    同一 pair 的多行候选（每谓词一行）合并为 1 条：取 similarity 最大的谓词作为该 pair 的预测。
    """
    groups: Dict[Tuple, List[Dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        groups[_pair_key(c)].append(c)

    collapsed: List[Dict[str, Any]] = []
    for _, rows in groups.items():
        pool = rows
        if exclude_no_relation:
            pool = [r for r in rows if r.get("predicted_predicate") != "no relation"]
        if not pool:
            continue
        best = max(pool, key=lambda x: float(x.get("similarity", 0.0)))
        collapsed.append(best)
    return collapsed


def load_gt_from_test_json(gt_path: str):
    """
    返回三元组，与 Scene-Graph-Benchmark / RAHP predcls 的 _compute_pred_matches 对齐：
      gt_edges: {image_id: [edge_dict, ...]} —— 每条 GT 关系一行（保留重复），顺序同 JSON relations。
      gt_obj_map: {image_id: {object_id: class_name}}
      id_to_box: {image_id: {object_id: (x1,y1,x2,y2)}} —— 用于预测侧与 GT 侧框的 IoU。

    edge_dict: sid, oid, pred_n, s_cls, o_cls, has_boxes, sub_box, obj_box
    """
    with open(gt_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    gt_edges: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    gt_obj_map: Dict[Any, Dict[Any, str]] = defaultdict(dict)
    id_to_box: Dict[Any, Dict[Any, Tuple[float, float, float, float]]] = defaultdict(dict)
    for item in data:
        iid = _norm_image_id(item["image_id"])
        id2cls: Dict[Any, str] = {}
        for obj in item.get("objects", []):
            oid = _norm_id(obj.get("id"))
            cls_name = str(obj.get("class_name", "")).strip()
            if oid is not None and cls_name:
                id2cls[oid] = cls_name
            bbox = obj.get("bbox")
            if oid is not None and bbox is not None and len(bbox) >= 4:
                id_to_box[iid][oid] = tuple(float(bbox[j]) for j in range(4))
        gt_obj_map[iid] = id2cls
        for rel in item.get("relations", []):
            sid = _norm_id(rel.get("subject_id"))
            oid = _norm_id(rel.get("object_id"))
            pred = _norm_predicate_label(rel.get("predicate", ""))
            s_cls = id2cls.get(sid, "")
            o_cls = id2cls.get(oid, "")
            if not pred or not s_cls or not o_cls or sid is None or oid is None:
                continue
            sub_box = id_to_box[iid].get(sid)
            obj_box = id_to_box[iid].get(oid)
            has_boxes = sub_box is not None and obj_box is not None
            gt_edges[iid].append(
                {
                    "sid": sid,
                    "oid": oid,
                    "pred_n": pred,
                    "s_cls": s_cls,
                    "o_cls": o_cls,
                    "has_boxes": has_boxes,
                    "sub_box": sub_box,
                    "obj_box": obj_box,
                }
            )
    return dict(gt_edges), dict(gt_obj_map), dict(id_to_box)


def load_gt_from_stage3_all_relations(stage3: Dict[str, Any]):
    """
    从 stage3 all_relations 构建 GT 边列表（通常无 bbox）。
    无框时匹配退化为 (subject_id, object_id, predicate) 与 GT 边完全一致（实例级）。
    """
    rels = stage3.get("all_relations") or []
    gt_edges: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    gt_obj_map: Dict[Any, Dict[Any, str]] = defaultdict(dict)
    for r in rels:
        iid = _norm_image_id(r.get("image_id"))
        sid = _norm_id(r.get("subject_id"))
        oid = _norm_id(r.get("object_id"))
        pred = _norm_predicate_label(r.get("gt_predicate") or "")
        s_cls = str(r.get("subject", "")).strip()
        o_cls = str(r.get("object", "")).strip()
        if sid is not None and s_cls:
            gt_obj_map[iid][sid] = s_cls
        if oid is not None and o_cls:
            gt_obj_map[iid][oid] = o_cls
        if not pred or not s_cls or not o_cls or sid is None or oid is None:
            continue
        gt_edges[iid].append(
            {
                "sid": sid,
                "oid": oid,
                "pred_n": pred,
                "s_cls": s_cls,
                "o_cls": o_cls,
                "has_boxes": False,
                "sub_box": None,
                "obj_box": None,
            }
        )
    return dict(gt_edges), dict(gt_obj_map), {}


def load_gt_instance_edges_from_test_json(gt_path: str) -> Dict[Any, Set[Tuple[Any, Any, str]]]:
    """
    实例级 GT：{image_id: set of (subject_id, object_id, predicate)}。
    供混淆矩阵等需按物体 id 对齐 pair 的工具；评测 Recall 用 load_gt_from_test_json（边列表 + IoU）。
    """
    with open(gt_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: Dict[Any, Set[Tuple[Any, Any, str]]] = defaultdict(set)
    for item in data:
        iid = _norm_image_id(item["image_id"])
        for rel in item.get("relations", []):
            sid = _norm_id(rel.get("subject_id"))
            oid = _norm_id(rel.get("object_id"))
            pred = _norm_predicate_label(rel.get("predicate", ""))
            if pred and sid is not None and oid is not None:
                out[iid].add((sid, oid, pred))
    return dict(out)


def load_gt_instance_edges_from_stage3_all_relations(
    stage3: Dict[str, Any],
) -> Dict[Any, Set[Tuple[Any, Any, str]]]:
    """实例级 GT，来自 stage3 JSON 的 all_relations。"""
    rels = stage3.get("all_relations") or []
    out: Dict[Any, Set[Tuple[Any, Any, str]]] = defaultdict(set)
    for r in rels:
        iid = _norm_image_id(r.get("image_id"))
        sid = _norm_id(r.get("subject_id"))
        oid = _norm_id(r.get("object_id"))
        pred = _norm_predicate_label(r.get("gt_predicate") or "")
        if pred and sid is not None and oid is not None:
            out[iid].add((sid, oid, pred))
    return dict(out)


def get_per_image_candidate_lists(stage3: Dict[str, Any]) -> Dict[Any, List[Dict[str, Any]]]:
    if "per_image_all_candidates" in stage3 and stage3["per_image_all_candidates"]:
        return dict(stage3["per_image_all_candidates"])
    if "per_image_candidates" in stage3 and stage3["per_image_candidates"]:
        return dict(stage3["per_image_candidates"])
    if "per_image_top100_candidates" in stage3 and stage3["per_image_top100_candidates"]:
        print(
            "⚠️  仅找到 per_image_top100_candidates，pair 内谓词可能不全，"
            "per-pair argmax 可能不准；建议使用含 per_image_all_candidates 的完整 Stage3 输出。",
            file=sys.stderr,
        )
        return dict(stage3["per_image_top100_candidates"])
    raise KeyError(
        "JSON 中缺少 per_image_all_candidates / per_image_candidates / per_image_top100_candidates"
    )


def _bbox_iou_xyxy(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    """xyxy 格式 IoU，与 maskrcnn bbox_overlaps predcls 用法一致。"""
    ax1, ay1, ax2, ay2 = (float(a[0]), float(a[1]), float(a[2]), float(a[3]))
    bx1, by1, bx2, by2 = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = aa + bb - inter
    return (inter / union) if union > 0.0 else 0.0


def _pred_matches_gt_edge(
    pred: Dict[str, Any],
    edge: Dict[str, Any],
    id_to_box: Dict[Any, Tuple[float, float, float, float]],
    obj_map: Dict[Any, str],
    iou_thres: float,
) -> bool:
    """
    对齐 RAHP/ACC `_compute_pred_matches`（predcls）：
    - 类别三元组 (sub_cls, pred, obj_cls) 一致；
    - 若 GT 边带 bbox：预测 (subject_id, object_id) 对应框与 GT 边主客体框 IoU 均 >= iou_thres；
    - 若无 bbox（如 all_relations）：要求 (subject_id, object_id, predicate) 与 GT 边完全相同。
    """
    ps = _norm_id(pred.get("subject_id"))
    po = _norm_id(pred.get("object_id"))
    pp = _norm_predicate_label(pred.get("predicted_predicate") or pred.get("predicate"))
    if ps is None or po is None or not pp:
        return False

    gs = edge["sid"]
    go = edge["oid"]
    gp = edge["pred_n"]
    if pp != gp:
        return False

    s_cls_p = obj_map.get(ps, "")
    o_cls_p = obj_map.get(po, "")
    if not s_cls_p or not o_cls_p:
        return False
    if s_cls_p != edge["s_cls"] or o_cls_p != edge["o_cls"]:
        return False

    if edge.get("has_boxes") and edge.get("sub_box") is not None and edge.get("obj_box") is not None:
        pb_s = id_to_box.get(ps)
        pb_o = id_to_box.get(po)
        if pb_s is None or pb_o is None:
            return False
        if _bbox_iou_xyxy(pb_s, edge["sub_box"]) < iou_thres:
            return False
        if _bbox_iou_xyxy(pb_o, edge["obj_box"]) < iou_thres:
            return False
        return True

    return (ps, po) == (gs, go)


def _matched_gt_indices_from_topk(
    topk: List[Dict[str, Any]],
    gt_edges: List[Dict[str, Any]],
    id_to_box: Dict[Any, Tuple[float, float, float, float]],
    obj_map: Dict[Any, str],
    iou_thres: float,
) -> Set[int]:
    """GT 关系按下标计：任一 Top-K 预测满足 _pred_matches_gt_edge 则该 GT 边算被召回。"""
    matched: Set[int] = set()
    for gi, edge in enumerate(gt_edges):
        for pred in topk:
            if _pred_matches_gt_edge(pred, edge, id_to_box, obj_map, iou_thres):
                matched.add(gi)
                break
    return matched


def _pred_triplet_key(
    pred: Dict[str, Any],
    obj_map: Dict[Any, str],
) -> Optional[Tuple[str, str, str]]:
    """将一条预测转为类别级三元组 (subject_class, predicate, object_class)。"""
    sid = _norm_id(pred.get("subject_id"))
    oid = _norm_id(pred.get("object_id"))
    p = _norm_predicate_label(pred.get("predicted_predicate") or pred.get("predicate"))
    if sid is None or oid is None or not p:
        return None
    s_cls = obj_map.get(sid, "")
    o_cls = obj_map.get(oid, "")
    if not s_cls or not o_cls:
        return None
    return (s_cls, p, o_cls)


def compute_recall_at_k_pair_top1(
    per_image_collapsed: Dict[Any, List[Dict[str, Any]]],
    gt_edges_by_image: Dict[Any, List[Dict[str, Any]]],
    gt_obj_map: Dict[Any, Dict[Any, str]],
    id_to_box_by_image: Dict[Any, Dict[Any, Tuple[float, float, float, float]]],
    k: int,
    iou_thres: float = 0.5,
) -> Dict[str, Any]:
    """
    每张图：pair 级预测按 similarity 排序取 Top-K；GT 按 **关系条数**（与 RAHP gt_rels 行数一致）。
    匹配：类别三元组一致 +（有 bbox 时）主/客体框 IoU >= iou_thres，对齐
    Scene-Graph-Benchmark / RAHP `_compute_pred_matches` predcls。
    """
    per_image_results: List[Dict[str, Any]] = []
    totals = {
        "all": [0, 0],
        "base": [0, 0],
        "novel": [0, 0],
    }

    macro_sum = {"all": 0.0, "base": 0.0, "novel": 0.0}
    macro_n = {"all": 0, "base": 0, "novel": 0}

    all_image_ids = sorted(
        set(per_image_collapsed.keys()) | set(gt_edges_by_image.keys()),
        key=lambda x: (str(type(x)), str(x)),
    )

    for image_id in all_image_ids:
        gt_edges = gt_edges_by_image.get(image_id, [])
        collapsed = per_image_collapsed.get(image_id, [])
        obj_map = gt_obj_map.get(image_id, {})
        id_to_box = id_to_box_by_image.get(image_id, {})
        if not gt_edges:
            continue

        sorted_preds = sorted(collapsed, key=lambda x: float(x.get("similarity", 0.0)), reverse=True)
        topk = sorted_preds[: min(k, len(sorted_preds))]

        matched = _matched_gt_indices_from_topk(topk, gt_edges, id_to_box, obj_map, iou_thres)
        n_gt = len(gt_edges)

        base_idx = {
            i
            for i, e in enumerate(gt_edges)
            if PREDICATE_CATEGORY_MAPPING.get(e["pred_n"], "base") == "base"
        }
        novel_idx = {
            i
            for i, e in enumerate(gt_edges)
            if PREDICATE_CATEGORY_MAPPING.get(e["pred_n"], "base") == "novel"
        }

        def _safe_r(hit: int, den: int) -> float:
            return hit / den if den else 0.0

        r_all = _safe_r(len(matched), n_gt)
        r_b = _safe_r(len(matched & base_idx), len(base_idx))
        r_n = _safe_r(len(matched & novel_idx), len(novel_idx))

        per_image_results.append(
            {
                "image_id": image_id,
                "k": k,
                "actual_k": len(topk),
                "recall@k": r_all,
                "recall@k_base": r_b,
                "recall@k_novel": r_n,
                "recalled": len(matched),
                "total_gt": n_gt,
                "recalled_base": len(matched & base_idx),
                "total_gt_base": len(base_idx),
                "recalled_novel": len(matched & novel_idx),
                "total_gt_novel": len(novel_idx),
            }
        )

        totals["all"][0] += len(matched)
        totals["all"][1] += n_gt
        totals["base"][0] += len(matched & base_idx)
        totals["base"][1] += len(base_idx)
        totals["novel"][0] += len(matched & novel_idx)
        totals["novel"][1] += len(novel_idx)

        macro_sum["all"] += r_all
        macro_n["all"] += 1
        if base_idx:
            macro_sum["base"] += r_b
            macro_n["base"] += 1
        if novel_idx:
            macro_sum["novel"] += r_n
            macro_n["novel"] += 1

    def _overall(tag: str) -> float:
        a, b = totals[tag]
        return a / b if b else 0.0

    return {
        "k": k,
        "iou_threshold": iou_thres,
        "avg_recall@k": macro_sum["all"] / macro_n["all"] if macro_n["all"] else 0.0,
        "overall_recall@k": _overall("all"),
        "avg_recall@k_base": macro_sum["base"] / macro_n["base"] if macro_n["base"] else 0.0,
        "overall_recall@k_base": _overall("base"),
        "avg_recall@k_novel": macro_sum["novel"] / macro_n["novel"] if macro_n["novel"] else 0.0,
        "overall_recall@k_novel": _overall("novel"),
        "total_images_evaluated": macro_n["all"],
        "total_recalled": totals["all"][0],
        "total_gt": totals["all"][1],
        "per_image_results": per_image_results,
    }


def compute_mean_recall_at_k_pair_top1(
    per_image_collapsed: Dict[Any, List[Dict[str, Any]]],
    gt_edges_by_image: Dict[Any, List[Dict[str, Any]]],
    gt_obj_map: Dict[Any, Dict[Any, str]],
    id_to_box_by_image: Dict[Any, Dict[Any, Tuple[float, float, float, float]]],
    k: int,
    iou_thres: float = 0.5,
) -> Dict[str, Any]:
    """
    Mean Recall@K：对每个谓词类 p，先在每张含该 GT 的图上算 recall，再对图取平均，最后对 50 类取平均。
    匹配规则与 compute_recall_at_k_pair_top1 相同（类别 + IoU / 无框时实例 id）。
    """
    predicate_recall_lists: Dict[str, List[float]] = {p: [] for p in ALL_PREDICATE_NAMES}
    predicate_hit_total: Dict[str, Dict[str, int]] = {
        p: {"hit": 0, "total": 0} for p in ALL_PREDICATE_NAMES
    }

    for image_id, gt_edges in gt_edges_by_image.items():
        if not gt_edges:
            continue
        collapsed = per_image_collapsed.get(image_id, [])
        obj_map = gt_obj_map.get(image_id, {})
        id_to_box = id_to_box_by_image.get(image_id, {})
        sorted_preds = sorted(collapsed, key=lambda x: float(x.get("similarity", 0.0)), reverse=True)
        topk = sorted_preds[: min(k, len(sorted_preds))]
        matched = _matched_gt_indices_from_topk(topk, gt_edges, id_to_box, obj_map, iou_thres)

        pred_to_indices: Dict[str, List[int]] = defaultdict(list)
        for i, e in enumerate(gt_edges):
            pn = e["pred_n"]
            if pn in predicate_recall_lists:
                pred_to_indices[pn].append(i)

        for predicate, idx_list in pred_to_indices.items():
            n_gt = len(idx_list)
            if n_gt <= 0:
                continue
            hit = sum(1 for i in idx_list if i in matched)
            predicate_recall_lists[predicate].append(hit / n_gt)
            predicate_hit_total[predicate]["hit"] += hit
            predicate_hit_total[predicate]["total"] += n_gt

    per_predicate: Dict[str, Any] = {}
    recalls_all: List[float] = []
    recalls_base: List[float] = []
    recalls_novel: List[float] = []

    for p in ALL_PREDICATE_NAMES:
        lst = predicate_recall_lists[p]
        if lst:
            avg_p = sum(lst) / len(lst)
        else:
            avg_p = 0.0
        ht = predicate_hit_total[p]
        cat = PREDICATE_CATEGORY_MAPPING.get(p, "base")
        micro_r = (ht["hit"] / ht["total"]) if ht["total"] else 0.0
        per_predicate[p] = {
            "recall": avg_p,
            "micro_recall@k": micro_r,
            "hit": ht["hit"],
            "total": ht["total"],
            "category": cat,
            "num_images_with_gt": len(lst),
        }
        recalls_all.append(avg_p)
        if cat == "base":
            recalls_base.append(avg_p)
        else:
            recalls_novel.append(avg_p)

    num_base = sum(1 for p in ALL_PREDICATE_NAMES if PREDICATE_CATEGORY_MAPPING.get(p) == "base")
    num_novel = NUM_PREDICATES - num_base

    mean_r = sum(recalls_all) / NUM_PREDICATES
    mean_r_base = sum(recalls_base) / num_base if num_base else 0.0
    mean_r_novel = sum(recalls_novel) / num_novel if num_novel else 0.0

    return {
        "k": k,
        "iou_threshold": iou_thres,
        "mean_recall@k": mean_r,
        "mean_recall@k_base": mean_r_base,
        "mean_recall@k_novel": mean_r_novel,
        "total_predicates": NUM_PREDICATES,
        "num_base_predicates": num_base,
        "num_novel_predicates": num_novel,
        "per_predicate_recall": per_predicate,
    }


def run_evaluation(
    stage3_path: str,
    gt_path: Optional[str],
    k_list: List[int],
    exclude_no_relation: bool,
    iou_thres: float = 0.5,
) -> Dict[str, Any]:
    with open(stage3_path, "r", encoding="utf-8") as f:
        stage3 = json.load(f)

    per_image_raw = normalize_per_image_map(get_per_image_candidate_lists(stage3))
    per_image_collapsed: Dict[Any, List[Dict[str, Any]]] = {}
    for iid, cands in per_image_raw.items():
        per_image_collapsed[iid] = collapse_per_pair_top1(cands, exclude_no_relation=exclude_no_relation)

    if gt_path:
        gt_edges, gt_obj_map, id_to_box = load_gt_from_test_json(gt_path)
    else:
        gt_edges, gt_obj_map, id_to_box = load_gt_from_stage3_all_relations(stage3)
        if not gt_edges:
            raise SystemExit(
                "未提供 --gt_file，且 stage3 JSON 中 all_relations 为空，无法构建 GT。"
            )

    results_by_k: Dict[str, Any] = {}
    for k in k_list:
        r = compute_recall_at_k_pair_top1(
            per_image_collapsed,
            gt_edges,
            gt_obj_map,
            id_to_box,
            k=k,
            iou_thres=iou_thres,
        )
        m = compute_mean_recall_at_k_pair_top1(
            per_image_collapsed,
            gt_edges,
            gt_obj_map,
            id_to_box,
            k=k,
            iou_thres=iou_thres,
        )
        results_by_k[str(k)] = {"recall@k": r, "mean_recall@k": m}

    out = {
        "stage3_file": os.path.abspath(stage3_path),
        "gt_file": os.path.abspath(gt_path) if gt_path else None,
        "iou_threshold": iou_thres,
        "pair_aggregation": "per_pair_argmax_similarity",
        "exclude_no_relation_from_argmax": exclude_no_relation,
        "evaluation_note": (
            "Recall@K / mR@K: 每图 pair 内 argmax 谓词后按 similarity 取 Top-K。"
            "匹配对齐 RAHP/Scene-Graph-Benchmark predcls 的 _compute_pred_matches："
            "类别三元组一致，且预测主体/客体框与 GT 该关系主客体框 IoU 均 >= iou_threshold（默认 0.5）。"
            "GT 来自 test JSON 且物体含 bbox 时启用 IoU；--use_stage3_gt（all_relations 无框）时退化为"
            "(subject_id, object_id, predicate) 与 GT 边完全一致。"
        ),
        "results_by_k": results_by_k,
    }
    return out


def _print_per_predicate_table(
    mean_block: Dict[str, Any],
    k: int,
    sort_by: str = "micro",
) -> None:
    """打印每个谓词的 mR@K 相关指标（含 micro hit/total）。"""
    pp = mean_block.get("per_predicate_recall") or {}
    rows = []
    for pred, st in pp.items():
        micro = float(st.get("micro_recall@k", 0.0))
        mean_r = float(st.get("recall", 0.0))
        hit = int(st.get("hit", 0))
        tot = int(st.get("total", 0))
        cat = st.get("category", "")
        nimg = int(st.get("num_images_with_gt", 0))
        rows.append((pred, cat, micro, mean_r, hit, tot, nimg))

    if sort_by == "alpha":
        rows.sort(key=lambda x: x[0])
    else:
        rows.sort(key=lambda x: (-x[2], -x[4], x[0]))

    print(f"\n  --- 各谓词表现 (mR@K / micro R@K, K={k}) ---")
    print(
        f"  {'predicate':<22} {'cat':<6} {'micro_R@K':>10} {'hit/total':>14} "
        f"{'mean_R@K':>10} {'#imgs':>6}"
    )
    print(f"  {'-'*22} {'-'*6} {'-'*10} {'-'*14} {'-'*10} {'-'*6}")
    for pred, cat, micro, mean_r, hit, tot, nimg in rows:
        ht = f"{hit}/{tot}" if tot else "0/0"
        print(
            f"  {pred:<22} {cat:<6} {micro:>10.4f} {ht:>14} {mean_r:>10.4f} {nimg:>6d}"
        )
    print(
        "  (micro_R@K: 全局 hit/GT 数；mean_R@K: 先按图算 recall 再对图平均；"
        "无 GT 的谓词 micro 记为 0)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage3 OV-SGG 评测（pair 内 argmax + Recall@K / mR@K，All/Base/Novel）")
    parser.add_argument(
        "--stage3_file",
        type=str,
        default=DEFAULT_STAGE3_FILE,
        help=f"Stage3 输出 JSON（含 per_image_all_candidates 为佳），默认: {DEFAULT_STAGE3_FILE}",
    )
    parser.add_argument(
        "--gt_file",
        type=str,
        default=DEFAULT_GT_FILE,
        help=f"VG 格式测试集 JSON（GT）；默认: {DEFAULT_GT_FILE}；与 --use_stage3_gt 互斥",
    )
    parser.add_argument(
        "--use_stage3_gt",
        action="store_true",
        help="不从 --gt_file 读 GT，改用 stage3 JSON 中的 all_relations（与默认 GT 文件二选一）",
    )
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[50, 100],
        help="Recall@K / Mean Recall@K 的 K 列表，默认 50 100",
    )
    parser.add_argument(
        "--iou_threshold",
        type=float,
        default=0.5,
        help="predcls 式匹配：预测主/客体框与 GT 该边主/客体框 IoU 阈值（默认 0.5，与 RAHP TEST.RELATION.IOU_THRESHOLD 一致）",
    )
    parser.add_argument(
        "--include_no_relation_in_argmax",
        action="store_true",
        help="pair 内 argmax 时若包含 no relation（默认排除，与 Stage3 非 bg 排序习惯一致）",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=DEFAULT_OUTPUT_JSON,
        help=f"将完整指标写入该路径，默认: {DEFAULT_OUTPUT_JSON}；设为 none 或空字符串则只打印不落盘",
    )
    parser.add_argument(
        "--no_per_predicate",
        action="store_true",
        help="不打印逐谓词表格（默认会打印）",
    )
    parser.add_argument(
        "--per_predicate_sort",
        type=str,
        choices=["micro", "alpha"],
        default="micro",
        help="谓词表排序：micro=按 micro R@K 降序，alpha=按名字",
    )
    args = parser.parse_args()

    gt_path: Optional[str] = None if args.use_stage3_gt else args.gt_file

    out_path = (args.output_json or "").strip()
    if out_path.lower() in ("none", "null", ""):
        out_path = ""

    exclude_no = not args.include_no_relation_in_argmax
    report = run_evaluation(
        args.stage3_file,
        gt_path,
        k_list=args.k,
        exclude_no_relation=exclude_no,
        iou_thres=args.iou_threshold,
    )

    print("=" * 80)
    print(
        "Stage3 OV-SGG 评测（pair argmax → Top-K；类别 + 双框 IoU≥"
        f"{args.iou_threshold}，与 RAHP predcls 一致）"
    )
    print("=" * 80)
    print(f"Stage3: {report['stage3_file']}")
    print(f"GT: {report['gt_file'] or 'from stage3 all_relations'}")
    print(f"指标输出: {out_path or '(仅终端，未写文件)'}")
    print(f"Argmax 池: {'含 no relation' if not exclude_no else '排除 no relation'}")
    print(f"IoU 阈值: {args.iou_threshold}")

    for k_str, block in report["results_by_k"].items():
        k = int(k_str)
        r = block["recall@k"]
        m = block["mean_recall@k"]
        print(f"\n--- K = {k} ---")
        print(
            f"Recall@{k}  [All]   按图平均: {r['avg_recall@k']:.4f}  |  总体(micro): {r['overall_recall@k']:.4f}  "
            f"({r['total_recalled']}/{r['total_gt']})"
        )
        print(
            f"Recall@{k}  [Base]  按图平均: {r['avg_recall@k_base']:.4f}  |  总体: {r['overall_recall@k_base']:.4f}"
        )
        print(
            f"Recall@{k}  [Novel] 按图平均: {r['avg_recall@k_novel']:.4f}  |  总体: {r['overall_recall@k_novel']:.4f}"
        )
        print(
            f"mR@{k}      [All]   {m['mean_recall@k']:.4f}  ({m['mean_recall@k']*100:.2f}%)  / 50 谓词"
        )
        print(f"mR@{k}      [Base]  {m['mean_recall@k_base']:.4f}  ({m['mean_recall@k_base']*100:.2f}%)")
        print(f"mR@{k}      [Novel] {m['mean_recall@k_novel']:.4f}  ({m['mean_recall@k_novel']*100:.2f}%)")

        show_pp = not args.no_per_predicate
        if show_pp:
            _print_per_predicate_table(m, k=k, sort_by=args.per_predicate_sort)

    if out_path:
        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n已写入: {out_path}")


if __name__ == "__main__":
    main()
