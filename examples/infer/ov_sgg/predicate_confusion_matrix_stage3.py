#!/usr/bin/env python3
"""
根据 Stage3 预测 JSON（与 evaluate_stage3_ovsgg.py 相同输入）统计 **50 谓词混淆矩阵**。

定义（与 OV-SGG pair-top1 一致）：
- 对每个 (image_id, subject_id, object_id)，在候选中先做 pair 内 argmax（默认排除
  ``no relation``，与 evaluate 默认一致），得到唯一 ``predicted_predicate``。
- 对每条 GT 三元组 (s, o, gt_predicate)，若 gt_predicate 属于 VG150 的 50 类，则计一行：
  行 = GT 谓词，列 = 该 pair 的上述预测谓词。

输出：
- ``--out_xlsx``：Excel（需 openpyxl）含谓词表 ``proportion`` / ``count``，以及 ``relation_families`` 对应的
  ``family_proportion`` / ``family_count``；若无 openpyxl 则写出谓词 ``*_proportion.csv`` / ``*_count.csv``，
  并额外写出 ``*_family_proportion.csv`` / ``*_family_count.csv``（在能加载族映射时）。
- 热力图：谓词 **两张**（行占比 + 原始计数）；``relation_families`` **两张**（行占比 + 计数）。
  路径由 ``--out_heatmap`` 推导：``<stem>_prop.png``、``<stem>_count.png``、``<stem>_family_prop.png``、``<stem>_family_count.png``。

用法:
  python predicate_confusion_matrix_stage3.py
  python predicate_confusion_matrix_stage3.py --stage3_file /path/to/stage3.json --gt_file /path/to/test.json
  python predicate_confusion_matrix_stage3.py --use_stage3_gt
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import evaluate_stage3_ovsgg as ev

_OV_SGG_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PREDICATE_TEMPLATES_JSON = os.path.join(_OV_SGG_DIR, "predicate_probe_templates.json")


def _build_pair_index(collapsed: List[Dict[str, Any]]) -> Dict[Tuple, Dict[str, Any]]:
    m: Dict[Tuple, Dict[str, Any]] = {}
    for row in collapsed:
        m[ev._pair_key(row)] = row
    return m


def accumulate_confusion(
    per_image_collapsed: Dict[Any, List[Dict[str, Any]]],
    gt_per_image: Dict[Any, Set[Tuple[Any, Any, str]]],
    predicate_list: List[str],
) -> Tuple[Any, Dict[str, int]]:
    """
    返回 (cm, stats)。cm[i,j] = GT 为 predicate_list[i]、预测为 predicate_list[j] 的 GT 边数。
    """
    import numpy as np

    n = len(predicate_list)
    p2i = {p: i for i, p in enumerate(predicate_list)}
    cm = np.zeros((n, n), dtype=np.int64)
    stats = {
        "gt_triples_in_50": 0,
        "gt_triples_skipped_unknown_gt_pred": 0,
        "gt_triples_missing_collapsed_pair": 0,
        "gt_triples_pred_not_in_50": 0,
    }

    for image_id, gt_set in gt_per_image.items():
        collapsed = per_image_collapsed.get(image_id, [])
        pair_index = _build_pair_index(collapsed)

        for sid, oid, gt_pred in gt_set:
            gt_pred_n = ev._norm_predicate_label(gt_pred)
            if gt_pred_n not in p2i:
                stats["gt_triples_skipped_unknown_gt_pred"] += 1
                continue

            stats["gt_triples_in_50"] += 1
            pk = ("id", ev._norm_id(sid), ev._norm_id(oid))
            row = pair_index.get(pk)
            if row is None:
                stats["gt_triples_missing_collapsed_pair"] += 1
                continue

            pred_p = ev._norm_predicate_label(
                row.get("predicted_predicate") or row.get("predicate") or ""
            )
            if pred_p not in p2i:
                stats["gt_triples_pred_not_in_50"] += 1
                continue

            gi = p2i[gt_pred_n]
            pi = p2i[pred_p]
            cm[gi, pi] += 1

    return cm, stats


def load_predicate_family_map(
    templates_json: str,
) -> Tuple[Optional[List[str]], Optional[Dict[str, str]]]:
    """
    从 predicate_probe_templates.json 读取 relation_families，返回 (sorted 族名列表, 谓词->族名)。
    文件不存在或缺少 relation_families 时返回 (None, None)。
    """
    if not templates_json or not os.path.isfile(templates_json):
        return None, None
    with open(templates_json, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    rf = cfg.get("relation_families")
    if not isinstance(rf, dict) or not rf:
        return None, None
    p2f: Dict[str, str] = {}
    for fam, preds in rf.items():
        fam_s = str(fam).strip()
        if not isinstance(preds, list):
            continue
        for p in preds:
            p2f[str(p).strip()] = fam_s
    families = sorted(rf.keys(), key=lambda x: str(x))
    return families, p2f


def predicate_cm_to_family_cm(
    cm: Any,
    predicate_labels: List[str],
    families: List[str],
    predicate_to_family: Dict[str, str],
) -> Tuple[Any, List[str]]:
    """
    将谓词级混淆矩阵按 GT/预测谓词所属 relation_families 聚合为族级矩阵。
    若某谓词不在映射中，归入 "__unmapped__" 行/列（仅在该情况出现时加入标签列表）。
    """
    import numpy as np

    unmapped = "__unmapped__"
    fam_list = [str(f) for f in families]
    for p in predicate_labels:
        if p not in predicate_to_family:
            if unmapped not in fam_list:
                fam_list = list(fam_list) + [unmapped]
            break
    f2i = {f: i for i, f in enumerate(fam_list)}
    k = len(fam_list)
    out = np.zeros((k, k), dtype=np.int64)
    n = len(predicate_labels)
    for i in range(n):
        gi = f2i[predicate_to_family.get(predicate_labels[i], unmapped)]
        for j in range(n):
            gj = f2i[predicate_to_family.get(predicate_labels[j], unmapped)]
            out[gi, gj] += int(cm[i, j])
    return out, fam_list


def row_normalize_confusion(cm: Any) -> Any:
    """每行除以该行总和，得到「给定 GT 谓词时预测分布」占比；行和为 0 则保持全 0。"""
    import numpy as np

    arr = np.asarray(cm, dtype=float)
    row_sum = arr.sum(axis=1, keepdims=True)
    return np.divide(arr, row_sum, out=np.zeros_like(arr), where=row_sum > 0)


def _write_matrix_sheet_xlsx(
    ws: Any,
    labels: List[str],
    values: Any,
    as_float: bool,
    corner_label: str = "gt\\pred",
) -> None:
    from openpyxl.styles import Font

    n = len(labels)
    ws.cell(row=1, column=1, value=corner_label).font = Font(bold=True)
    for j, name in enumerate(labels, start=2):
        c = ws.cell(row=1, column=j, value=name)
        c.font = Font(bold=True)
    for i, name in enumerate(labels, start=2):
        c = ws.cell(row=i, column=1, value=name)
        c.font = Font(bold=True)
    for i in range(n):
        for j in range(n):
            v = float(values[i, j]) if as_float else int(values[i, j])
            ws.cell(row=i + 2, column=j + 2, value=v)


def _write_stats_block_xlsx(ws: Any, start_row: int, stats: Dict[str, int]) -> None:
    from openpyxl.styles import Font

    ws.cell(start_row, 1, value="# stats").font = Font(bold=True)
    r = start_row + 1
    for k, v in stats.items():
        ws.cell(r, 1, value=k)
        ws.cell(r, 2, value=v)
        r += 1


def save_xlsx_or_csv(
    cm: Any,
    cm_prop: Any,
    labels: List[str],
    out_path: str,
    stats: Dict[str, int],
    family_cm: Optional[Any] = None,
    family_cm_prop: Optional[Any] = None,
    family_labels: Optional[List[str]] = None,
) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
    """
    主表为行占比（proportion），并附带原始计数（count）；可选写入 relation_families 两张表。
    返回 (主文件路径, count_csv, family_prop_csv, family_count_csv)；非 csv 模式后两项为 None。
    """
    n = len(labels)
    count_csv_path: Optional[str] = None
    fam_prop_csv: Optional[str] = None
    fam_count_csv: Optional[str] = None
    has_family = (
        family_cm is not None
        and family_cm_prop is not None
        and family_labels
        and len(family_labels) > 0
    )

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
    except ImportError:
        base, _ = os.path.splitext(out_path)
        prop_path = base + "_proportion.csv"
        count_csv_path = base + "_count.csv"
        with open(prop_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["gt\\pred"] + labels)
            for i in range(n):
                w.writerow([labels[i]] + [f"{float(cm_prop[i, j]):.8f}" for j in range(n)])
            w.writerow([])
            w.writerow(["# stats"])
            for k, v in stats.items():
                w.writerow([k, v])
        with open(count_csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["gt\\pred"] + labels)
            for i in range(n):
                w.writerow([labels[i]] + [int(cm[i, j]) for j in range(n)])
        if has_family:
            nf = len(family_labels)
            fam_prop_csv = base + "_family_proportion.csv"
            fam_count_csv = base + "_family_count.csv"
            with open(fam_prop_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["gt_family\\pred_family"] + list(family_labels))
                for i in range(nf):
                    w.writerow(
                        [family_labels[i]]
                        + [f"{float(family_cm_prop[i, j]):.8f}" for j in range(nf)]
                    )
            with open(fam_count_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["gt_family\\pred_family"] + list(family_labels))
                for i in range(nf):
                    w.writerow([family_labels[i]] + [int(family_cm[i, j]) for j in range(nf)])
        return prop_path, count_csv_path, fam_prop_csv, fam_count_csv

    wb = Workbook()
    ws_p = wb.active
    ws_p.title = "proportion"
    _write_matrix_sheet_xlsx(ws_p, labels, cm_prop, as_float=True)

    ws_c = wb.create_sheet("count")
    _write_matrix_sheet_xlsx(ws_c, labels, cm, as_float=False)

    srow = n + 4
    for ws in (ws_p, ws_c):
        _write_stats_block_xlsx(ws, srow, stats)

    if has_family:
        nf = len(family_labels)
        ws_fp = wb.create_sheet("family_proportion")
        _write_matrix_sheet_xlsx(
            ws_fp,
            family_labels,
            family_cm_prop,
            as_float=True,
            corner_label="gt_family\\pred_family",
        )
        _write_stats_block_xlsx(ws_fp, nf + 4, stats)
        ws_fc = wb.create_sheet("family_count")
        _write_matrix_sheet_xlsx(
            ws_fc,
            family_labels,
            family_cm,
            as_float=False,
            corner_label="gt_family\\pred_family",
        )
        _write_stats_block_xlsx(ws_fc, nf + 4, stats)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    wb.save(out_path)
    return out_path, None, None, None


def save_heatmap(
    cm: Any,
    labels: List[str],
    out_png: str,
    figsize: Tuple[float, float],
    display: str = "proportion",
    title: str = "",
    xlabel: str = "predicted predicate",
    ylabel: str = "GT predicate",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm
    import numpy as np

    arr = np.asarray(cm, dtype=float)
    disp = arr
    if display == "count":
        cbar_label = "count"
        default_title = "Stage3 predicate confusion — counts (per-pair argmax)"
        vmax_c = float(np.nanmax(arr)) if arr.size else 1.0
        vmax_c = max(vmax_c, 1.0)
        # 计数多为长尾：gamma<1 把较小计数拉开，颜色更易区分
        norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax_c)
    else:
        cbar_label = "P(pred | GT row)"
        default_title = "Stage3 predicate confusion — row proportion (per-pair argmax)"
        # 行占比里非对角通常很小，线性映射会糊成一片暗色；压缩高段、拉开低段
        norm = PowerNorm(gamma=0.45, vmin=0.0, vmax=1.0)
    plot_title = title or default_title

    fig, ax = plt.subplots(figsize=figsize)
    # turbo：色相变化大，比默认 viridis 更易分辨相邻格
    im = ax.imshow(
        disp,
        aspect="auto",
        interpolation="nearest",
        cmap="turbo",
        norm=norm,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    fs = 6 if len(labels) > 12 else 8
    rot = 90 if len(labels) > 12 else 45
    ax.set_xticklabels(labels, rotation=rot, fontsize=fs, ha="right" if rot == 45 else "center")
    ax.set_yticklabels(labels, fontsize=fs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.set_title(plot_title)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage3 50 谓词混淆矩阵 → xlsx/csv + 热力图")
    parser.add_argument(
        "--stage3_file",
        type=str,
        default=ev.DEFAULT_STAGE3_FILE,
        help=f"Stage3 JSON，默认: {ev.DEFAULT_STAGE3_FILE}",
    )
    parser.add_argument(
        "--gt_file",
        type=str,
        default=ev.DEFAULT_GT_FILE,
        help=f"VG 测试 GT；与 --use_stage3_gt 互斥，默认: {ev.DEFAULT_GT_FILE}",
    )
    parser.add_argument(
        "--use_stage3_gt",
        action="store_true",
        help="使用 stage3 JSON 内 all_relations 作为 GT",
    )
    parser.add_argument(
        "--include_no_relation_in_argmax",
        action="store_true",
        help="pair 内 argmax 时包含 no relation（默认排除，与 evaluate_stage3_ovsgg 一致）",
    )
    parser.add_argument(
        "--out_xlsx",
        type=str,
        default="",
        help="混淆矩阵表格路径（默认: 与 stage3 同目录，文件名加 _predicate_cm.xlsx）",
    )
    parser.add_argument(
        "--out_heatmap",
        type=str,
        default="",
        help="谓词热力图路径基名：写出 <stem>_prop.png 与 <stem>_count.png；族级为 <stem>_family_prop.png / _family_count.png（默认 stem 同 stage3 文件名加 _predicate_cm_heatmap）",
    )
    parser.add_argument(
        "--no_heatmap",
        action="store_true",
        help="不生成热力图",
    )
    parser.add_argument(
        "--predicate_templates_json",
        type=str,
        default=DEFAULT_PREDICATE_TEMPLATES_JSON,
        help=f"含 relation_families 的 JSON，用于族级混淆矩阵；默认 {DEFAULT_PREDICATE_TEMPLATES_JSON}",
    )
    parser.add_argument(
        "--no_family_matrix",
        action="store_true",
        help="不计算/不写 relation_families 混淆矩阵（表与图）",
    )
    parser.add_argument(
        "--figsize",
        type=float,
        nargs=2,
        default=[16.0, 14.0],
        metavar=("W", "H"),
        help="谓词热力图尺寸（英寸），默认 16 14",
    )
    parser.add_argument(
        "--figsize_family",
        type=float,
        nargs=2,
        default=[10.0, 8.0],
        metavar=("W", "H"),
        help="relation_families 热力图尺寸（英寸），默认 10 8",
    )
    args = parser.parse_args()

    gt_path: Optional[str] = None if args.use_stage3_gt else args.gt_file

    with open(args.stage3_file, "r", encoding="utf-8") as f:
        stage3 = json.load(f)

    per_image_raw = ev.normalize_per_image_map(ev.get_per_image_candidate_lists(stage3))
    exclude_no = not args.include_no_relation_in_argmax
    per_image_collapsed: Dict[Any, List[Dict[str, Any]]] = {}
    for iid, cands in per_image_raw.items():
        per_image_collapsed[iid] = ev.collapse_per_pair_top1(cands, exclude_no_relation=exclude_no)

    # 混淆矩阵按 (subject_id, object_id) 取 pair-top1 预测，需实例级 GT（与 Recall 的类别级口径不同）
    if gt_path:
        gt_per_image = ev.load_gt_instance_edges_from_test_json(gt_path)
    else:
        gt_per_image = ev.load_gt_instance_edges_from_stage3_all_relations(stage3)
        if not gt_per_image:
            print("错误: 未提供 --gt_file 且 stage3 中 all_relations 为空。", file=sys.stderr)
            sys.exit(1)

    labels = list(ev.ALL_PREDICATE_NAMES)
    cm, stats = accumulate_confusion(per_image_collapsed, gt_per_image, labels)
    cm_prop = row_normalize_confusion(cm)

    fam_list: Optional[List[str]] = None
    p2f: Optional[Dict[str, str]] = None
    fam_cm: Optional[Any] = None
    fam_cm_prop: Optional[Any] = None
    if not args.no_family_matrix:
        fam_list, p2f = load_predicate_family_map(args.predicate_templates_json)
        if fam_list and p2f is not None:
            fam_cm, fam_list = predicate_cm_to_family_cm(cm, labels, fam_list, p2f)
            fam_cm_prop = row_normalize_confusion(fam_cm)
        else:
            print(
                "警告: 未加载 relation_families，跳过族级混淆矩阵（检查 --predicate_templates_json）。",
                file=sys.stderr,
            )

    stage3_base = os.path.splitext(os.path.abspath(args.stage3_file))[0]
    default_table = stage3_base + "_predicate_cm.xlsx"
    default_heatmap_stem = stage3_base + "_predicate_cm_heatmap"

    out_xlsx = (args.out_xlsx or "").strip() or default_table
    heat_arg = (args.out_heatmap or "").strip()
    if heat_arg:
        root, ext = os.path.splitext(heat_arg)
        heat_stem = root if ext.lower() in (".png", ".jpg", ".jpeg", ".pdf", ".svg") else heat_arg
    else:
        heat_stem = default_heatmap_stem

    written, count_csv, fam_prop_csv, fam_count_csv = save_xlsx_or_csv(
        cm,
        cm_prop,
        labels,
        out_xlsx,
        stats,
        family_cm=fam_cm,
        family_cm_prop=fam_cm_prop,
        family_labels=fam_list,
    )
    print(f"混淆矩阵表（主表为行占比）: {written}")
    if count_csv:
        print(f"原始计数表（csv）: {count_csv}")
    if fam_prop_csv:
        print(f"族级行占比表（csv）: {fam_prop_csv}")
    if fam_count_csv:
        print(f"族级计数表（csv）: {fam_count_csv}")
    print(
        "统计: "
        + ", ".join(f"{k}={v}" for k, v in stats.items())
    )

    if not args.no_heatmap:
        try:
            pred_prop_png = f"{heat_stem}_prop.png"
            pred_count_png = f"{heat_stem}_count.png"
            save_heatmap(
                cm_prop,
                labels,
                pred_prop_png,
                figsize=(args.figsize[0], args.figsize[1]),
                display="proportion",
            )
            save_heatmap(
                cm,
                labels,
                pred_count_png,
                figsize=(args.figsize[0], args.figsize[1]),
                display="count",
            )
            print(f"谓词热力图（行占比）: {pred_prop_png}")
            print(f"谓词热力图（计数）: {pred_count_png}")
            if fam_cm is not None and fam_cm_prop is not None and fam_list:
                fam_stem = f"{heat_stem}_family"
                fam_prop_png = f"{fam_stem}_prop.png"
                fam_count_png = f"{fam_stem}_count.png"
                save_heatmap(
                    fam_cm_prop,
                    fam_list,
                    fam_prop_png,
                    figsize=(args.figsize_family[0], args.figsize_family[1]),
                    display="proportion",
                    title="Stage3 relation_families confusion — row proportion (aggregated from predicates)",
                    xlabel="predicted family",
                    ylabel="GT family",
                )
                save_heatmap(
                    fam_cm,
                    fam_list,
                    fam_count_png,
                    figsize=(args.figsize_family[0], args.figsize_family[1]),
                    display="count",
                    title="Stage3 relation_families confusion — counts (aggregated from predicates)",
                    xlabel="predicted family",
                    ylabel="GT family",
                )
                print(f"族级热力图（行占比）: {fam_prop_png}")
                print(f"族级热力图（计数）: {fam_count_png}")
        except ImportError as e:
            print(f"跳过热力图（未安装 matplotlib: {e}）", file=sys.stderr)


if __name__ == "__main__":
    main()
