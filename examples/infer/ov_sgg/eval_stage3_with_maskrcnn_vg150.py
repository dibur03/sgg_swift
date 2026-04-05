#!/usr/bin/env python3
"""
将 predict_scene_graph_recall_stage3.py 产出的 JSON 接入 RAHP maskrcnn_benchmark 的 VG150 测评接口。

离线结果仍须与 **VG150 官方 test 划分** 对齐：脚本会按 image_id 从 HDF5 取 GT 框与关系，
仅把 Stage3 JSON 中的谓词分数填入 Motifs 式 rel_scores；不是「纯 JSON 自包含」评测。

与 evaluate_stage3_ovsgg.py 的区别：
- 本脚本使用 Neural Motifs / maskrcnn_benchmark 原版 SGG 流程：每对物体一条 pred_rel_scores
  分布（51 维含 background）。主 R（SGRecall）按行顺序取 pred_to_gt[:K]，行须为
  「全有序物体对」且按 rel_scores[:,1:].max 降序，与 RAHP 一致（见 candidates_to_rel_tensors）。
- evaluate_stage3_ovsgg.py 为 OV-SGG 自定义：每 pair 先在 50 谓词上 argmax，再按 pair 级分数
  全局 Top-K。两者数值不可直接对比。

依赖：在可 import maskrcnn_benchmark 的环境中运行；VG150 数据路径由 RAHP paths_catalog 与
环境变量 DATASET（或工程内 DATASET 目录）解析。

用法示例:
  python eval_stage3_with_maskrcnn_vg150.py \\
    --stage3_json /path/to/stage3.json \\
    --output_dir /path/to/eval_out \\
    --rahp_root /path/to/RAHP

  （默认 --config_file 为同目录 eval_stage3_maskrcnn_vg150.yaml；需改划分键可传
   RAHP 的 finetune.yaml 或追加 opts：DATASETS.VG150_SPLIT_KEY split_GLIPunseen）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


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
    out: Dict[Any, List[Dict[str, Any]]] = {}
    for k, v in raw.items():
        nk = _norm_image_id(k)
        if nk in out:
            out[nk].extend(v)
        else:
            out[nk] = list(v)
    return out


def _resolve_dataset_root(explicit: Optional[str]) -> str:
    """
    RAHP DatasetCatalog 需要能在 $DATASET/VG150/VG_100K 找到图像目录（及同级的 h5/json）。
    """
    vg_marker = os.path.join("VG150", "VG_100K")
    if explicit:
        root = os.path.abspath(explicit)
        if not os.path.isdir(os.path.join(root, vg_marker)):
            raise SystemExit(
                f"--dataset_root 无效：在 {root} 下未找到 {vg_marker}。"
                "请传入「包含 VG150 文件夹」的父目录（与 export DATASET= 相同）。"
            )
        return root
    env = os.environ.get("DATASET", "").strip()
    if env:
        eroot = os.path.abspath(env)
        if os.path.isdir(os.path.join(eroot, vg_marker)):
            return eroot
    # 与 evaluate_stage3_ovsgg.py 中常见布局一致
    candidates = [
        "/public/home/xiaojw2025/Workspace/RAHP/DATASET",
        os.path.join(os.path.expanduser("~"), "Workspace", "RAHP", "DATASET"),
    ]
    for c in candidates:
        if c and os.path.isdir(os.path.join(c, vg_marker)):
            return os.path.abspath(c)
    hint_env = f"环境变量 DATASET={env!r} 无效或未设置。" if env else "未设置环境变量 DATASET。"
    raise SystemExit(
        "未找到 VG150 数据目录。" + hint_env + "\n"
        "请任选其一：\n"
        "  export DATASET=/path/to/parent    # parent 下应有 VG150/VG_100K\n"
        "  或：  python .../eval_stage3_with_maskrcnn_vg150.py --dataset_root /path/to/parent ...\n"
        f"（已尝试常见路径: {candidates}）"
    )


def build_vg150_test_dataset(cfg, rahp_root: str):
    """与 RAHP make_data_loader 一致地构造 vg150_test（无 transforms）。"""
    from maskrcnn_benchmark.config.paths_catalog import DatasetCatalog
    from maskrcnn_benchmark.data.datasets import visual_genome150 as vg150_mod

    os.chdir(rahp_root)
    data = DatasetCatalog.get("vg150_test", cfg)
    factory = getattr(vg150_mod, data["factory"])
    args = dict(data["args"])
    args["transforms"] = None
    if args.get("tokenizer") is None:
        args["tokenizer"] = None
    return factory(**args)


def _define_vg150_eval_subset():
    from maskrcnn_benchmark.data.datasets.visual_genome150 import VG150Dataset

    class VG150EvalSubset(VG150Dataset):
        """仅含部分 test 图像；下标 i -> 原 test 集 _subset_orig_indices[i]。"""

        def __init__(self, base: VG150Dataset, subset_orig_indices: Sequence[int]):
            self.__dict__.update(base.__dict__)
            self._subset_orig_indices = tuple(int(x) for x in subset_orig_indices)
            self.filenames = [base.filenames[i] for i in self._subset_orig_indices]
            self.img_info = [base.img_info[i] for i in self._subset_orig_indices]

        def __len__(self) -> int:
            return len(self._subset_orig_indices)

        def get_img_info(self, index: int):
            return self.img_info[index]

        def get_groundtruth(self, index: int, evaluation: bool = False, flip_img: bool = False):
            o = self._subset_orig_indices[index]
            return VG150Dataset.get_groundtruth(self, o, evaluation=evaluation, flip_img=flip_img)

    return VG150EvalSubset


def _predicate_name_to_col(ind_to_predicates: List[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for i, name in enumerate(ind_to_predicates):
        if i == 0:
            continue
        out[str(name).strip()] = i
    return out


def _all_ordered_pairs(num_objs: int) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for i in range(num_objs):
        for j in range(num_objs):
            if i != j:
                pairs.append((i, j))
    return pairs


def candidates_to_rel_tensors(
    candidates: List[Dict[str, Any]],
    num_rel_classes: int,
    pred_name_to_col: Dict[str, int],
    num_gt_objects: int,
    has_gt_relations: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pair_vecs: Dict[Tuple[int, int], np.ndarray] = defaultdict(
        lambda: np.zeros(num_rel_classes, dtype=np.float32)
    )

    for c in candidates:
        sid = _norm_id(c.get("subject_id"))
        oid = _norm_id(c.get("object_id"))
        if sid is None or oid is None:
            continue
        if not isinstance(sid, int) or not isinstance(oid, int):
            continue
        pred_name = _norm_predicate_label(c.get("predicted_predicate", c.get("predicate", "")))
        if not pred_name or pred_name.lower() in ("no relation", "none", "n/a"):
            continue
        col = pred_name_to_col.get(pred_name)
        if col is None:
            continue
        sim = float(c.get("similarity", 0.0))
        key = (sid, oid)
        pair_vecs[key][col] = max(pair_vecs[key][col], sim)

    if not pair_vecs and has_gt_relations and num_gt_objects >= 2:
        for i, j in _all_ordered_pairs(num_gt_objects):
            vec = np.zeros(num_rel_classes, dtype=np.float32)
            vec[0] = 1e-6
            if num_rel_classes > 1:
                vec[1:] = 1.0 / float(num_rel_classes - 1)
            pair_vecs[(i, j)] = vec
    elif not pair_vecs and not has_gt_relations:
        z = torch.zeros((0, 2), dtype=torch.int64)
        zs = torch.zeros((0, num_rel_classes), dtype=torch.float32)
        zl = torch.zeros((0,), dtype=torch.int64)
        return z, zs, zl

    if not pair_vecs:
        z = torch.zeros((0, 2), dtype=torch.int64)
        zs = torch.zeros((0, num_rel_classes), dtype=torch.float32)
        zl = torch.zeros((0,), dtype=torch.int64)
        return z, zs, zl

    # 与 RAHP SGRecall 对齐：predcls 应对「所有有序物体对」各有一条 rel_scores；
    # SGRecall 用 pred_to_gt[:k]，等价于按「每行前景 max」降序取前 K 条预测（见 sgg_eval.py
    # pred_scores = rel_scores[:,1:].max(1) + pred_to_gt 行顺序）。
    if num_gt_objects >= 2:
        keys = _all_ordered_pairs(num_gt_objects)
        rows = []
        for k in keys:
            if k in pair_vecs:
                vec = pair_vecs[k].copy()
            else:
                vec = np.zeros(num_rel_classes, dtype=np.float32)
                vec[0] = 1.0
            max_fg = float(vec[1:].max()) if num_rel_classes > 1 else 0.0
            vec[0] = max(1e-6, float(1.0 - max_fg)) if max_fg > 0 else 1.0
            rows.append(vec)
        rel_scores = np.stack(rows, axis=0)
        rel_pair = np.array(keys, dtype=np.int64)
    else:
        keys = sorted(pair_vecs.keys())
        rel_pair = np.array(keys, dtype=np.int64)
        rows = []
        for k in keys:
            vec = pair_vecs[k].copy()
            max_fg = float(vec[1:].max()) if num_rel_classes > 1 else 0.0
            vec[0] = max(1e-6, float(1.0 - max_fg)) if max_fg > 0 else 1.0
            rows.append(vec)
        rel_scores = np.stack(rows, axis=0)

    pair_rank_score = rel_scores[:, 1:].max(axis=1)
    order = np.argsort(-pair_rank_score, kind="stable")
    rel_pair = rel_pair[order]
    rel_scores = rel_scores[order]

    pred_rel_scores = torch.from_numpy(rel_scores.astype(np.float32))
    rel_pair_idxs = torch.from_numpy(rel_pair)
    pred_rel_labels = pred_rel_scores[:, 1:].argmax(dim=1) + 1
    return rel_pair_idxs, pred_rel_scores, pred_rel_labels


def build_prediction_boxlist(
    gt_boxlist,
    img_w: int,
    img_h: int,
    rel_pair_idxs: torch.Tensor,
    pred_rel_scores: torch.Tensor,
    pred_rel_labels: torch.Tensor,
):
    from maskrcnn_benchmark.structures.bounding_box import BoxList

    bbox = gt_boxlist.bbox.clone().float()
    labels = gt_boxlist.get_field("labels").clone()
    scores = torch.ones(len(labels), dtype=torch.float32)

    bl = BoxList(bbox, (img_w, img_h), mode="xyxy")
    bl.add_field("labels", labels)
    bl.add_field("scores", scores)
    bl.add_field("rel_pair_idxs", rel_pair_idxs)
    bl.add_field("pred_rel_scores", pred_rel_scores)
    bl.add_field("pred_rel_labels", pred_rel_labels.long())
    return bl


def _build_vg_image_id_to_index(base_ds) -> Dict[Any, int]:
    m: Dict[Any, int] = {}
    for i in range(len(base_ds)):
        info = base_ds.img_info[i]
        vid = info["image_id"]
        m[vid] = i
        m[int(vid)] = i
        m[str(int(vid))] = i
    return m


def main():
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    default_rahp = os.environ.get("RAHP_ROOT", "/public/home/xiaojw2025/RAHP")
    default_stage3 = "/public/home/xiaojw2025/Data/stage3/qwen3vl_qwen3vlemb_4b_5000_alltop1_v2_level.json"
    default_cfg = os.path.join(_script_dir, "eval_stage3_maskrcnn_vg150.yaml")

    parser = argparse.ArgumentParser(
        description="Stage3 JSON -> maskrcnn_benchmark VG150 测评（Motifs 式 R@K/mR@K 等）。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
指标口径说明:
  本脚本调用 maskrcnn_benchmark 的 do_vg_evaluation，与 Neural Motifs 场景图 Recall 一致。
  evaluate_stage3_ovsgg.py 使用 pair 级 Top-K 的另一套口径，数值不可与本文结果直接对比。

建议:
  必须让 RAHP 能找到 VG150/VG_100K：设置 export DATASET=/path/to/parent（parent 下为 VG150/），
  或使用 --dataset_root /path/to/parent（脚本会写入环境变量 DATASET）。
  --rahp_root 用于 chdir + 解析配置中的相对路径。
""",
    )
    parser.add_argument("--stage3_json", type=str, default=default_stage3, help="Stage3 输出 JSON")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="/public/home/xiaojw2025/Workspace/RAHP/DATASET",
        help="含 VG150 子目录的根路径（其下应有 VG150/VG_100K）；不设则用环境变量 DATASET 或常见默认路径",
    )
    parser.add_argument(
        "--config_file",
        type=str,
        default=default_cfg,
        help="测评用 yaml（默认：与本脚本同目录的 eval_stage3_maskrcnn_vg150.yaml）",
    )
    parser.add_argument("--output_dir", type=str, default="/public/home/xiaojw2025/ms-swift/examples/output", help="写出 evaluation_res.txt 等")
    parser.add_argument("--rahp_root", type=str, default=default_rahp, help="RAHP 仓库根目录")
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="可选：覆写 cfg，例如 MODEL.ROI_RELATION_HEAD.USE_GT_BOX True",
    )
    args = parser.parse_args()

    ds_root = _resolve_dataset_root(args.dataset_root)
    os.environ["DATASET"] = ds_root

    rahp_root = os.path.abspath(args.rahp_root)
    if rahp_root not in sys.path:
        sys.path.insert(0, rahp_root)
    os.chdir(rahp_root)

    from maskrcnn_benchmark.config import cfg as mcfg
    from maskrcnn_benchmark.data.datasets.evaluation import evaluate
    from maskrcnn_benchmark.utils.logger import setup_logger

    mcfg.merge_from_file(args.config_file)
    if args.opts:
        mcfg.merge_from_list(args.opts)
    mcfg.freeze()

    os.makedirs(args.output_dir, exist_ok=True)
    setup_logger("maskrcnn_benchmark", args.output_dir, 0)

    with open(args.stage3_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "per_image_all_candidates" in data:
        per_image = normalize_per_image_map(data["per_image_all_candidates"])
    elif "per_image_top100_candidates" in data:
        per_image = normalize_per_image_map(data["per_image_top100_candidates"])
    elif "per_image_candidates" in data:
        per_image = normalize_per_image_map(data["per_image_candidates"])
    else:
        raise KeyError("JSON 中未找到 per_image_all_candidates / per_image_top100_candidates / per_image_candidates")

    base_ds = build_vg150_test_dataset(mcfg, rahp_root)
    id_to_idx = _build_vg_image_id_to_index(base_ds)

    subset_keys_sorted = sorted(per_image.keys(), key=lambda x: (isinstance(x, str), x))
    subset_orig: List[int] = []
    missing: List[Any] = []
    for k in subset_keys_sorted:
        nk = _norm_image_id(k)
        idx = id_to_idx.get(nk)
        if idx is None:
            missing.append(nk)
            continue
        subset_orig.append(idx)

    if missing:
        print(f"警告: {len(missing)} 个 image_id 不在当前 VG150 test 划分中（已跳过）。示例: {missing[:5]}")

    if not subset_orig:
        raise RuntimeError("没有可对齐的图像：请检查 Stage3 JSON 的 image_id 与 cfg 中 VG150 test 划分是否一致（如 DATASETS.VG150_SPLIT_KEY）。")

    VG150EvalSubset = _define_vg150_eval_subset()
    subset_ds = VG150EvalSubset(base_ds, subset_orig)

    num_rel_classes = mcfg.MODEL.ROI_RELATION_HEAD.NUM_CLASSES
    pred_name_to_col = _predicate_name_to_col(list(subset_ds.ind_to_predicates))

    # 预测 BoxList 的 image_size 必须与 GT BoxList 一致（来自 HDF5/标注），
    # 不能仅用 img_info 的 width/height：二者在部分 VG150 样本上不一致会导致
    # do_vg_evaluation 里 stagewise 的 boxlist_iou 报「image size 不同」。
    predictions = []
    for si in range(len(subset_ds)):
        gt = subset_ds.get_groundtruth(si, evaluation=True)
        info = subset_ds.get_img_info(si)
        gw, gh = gt.size
        w, h = int(gw), int(gh)
        vid = _norm_image_id(info["image_id"])
        cands = per_image.get(vid, [])

        n_obj = len(gt)
        rel_t = gt.get_field("relation_tuple")
        has_gt_rel = rel_t.numel() > 0 and rel_t.shape[0] > 0

        rp, rs, rl = candidates_to_rel_tensors(
            cands, num_rel_classes, pred_name_to_col, n_obj, bool(has_gt_rel)
        )
        if has_gt_rel and rp.shape[0] == 0 and n_obj >= 2:
            rp, rs, rl = candidates_to_rel_tensors(
                [], num_rel_classes, pred_name_to_col, n_obj, True
            )

        predictions.append(build_prediction_boxlist(gt, w, h, rp, rs, rl))

    evaluate(
        subset_ds,
        predictions,
        args.output_dir,
        config=mcfg,
        iou_types=("relations",),
        box_only=False,
    )
    print("完成。结果见:", os.path.join(args.output_dir, "evaluation_res.txt"))


if __name__ == "__main__":
    main()
