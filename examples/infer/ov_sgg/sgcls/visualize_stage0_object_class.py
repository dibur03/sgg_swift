#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据 ACC 导出的 stage0_object_class_results.json 可视化「按类的物体分类」效果。

输出：
  - per_class_stats.csv：每类样本数、正确数、准确率
  - confusion_top_pairs.csv：预测错误最多的 (GT类 -> 预测类) 对
  - figures/per_class_accuracy.png：每类准确率条形图（可筛掉样本过少的类）
  - figures/best_worst_classes.png：表现最好/最差若干类对比

依赖：matplotlib（可选 numpy）

用法：
  python visualize_stage0_object_class.py \\
    --input /path/to/stage0_acc_object_class_results.json \\
    --output_dir ./stage0_vis
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

# 绘图
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    np = None  # type: ignore


def load_predictions(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    preds = data.get("predictions", [])
    if not preds:
        raise ValueError(f"无 predictions 字段或为空: {path}")
    return preds


def aggregate_per_class(preds: List[dict]) -> Tuple[Dict[str, Dict[str, int]], Counter]:
    """
    按 GT 类别统计：总数、正确数。
    另统计错误预测的 (gt_class, pred_class) 频次。
    """
    per_gt: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    wrong_pairs: Counter = Counter()

    for p in preds:
        gt = p.get("gt_class")
        pr = p.get("pred_class")
        if gt is None or pr is None:
            continue
        gt, pr = str(gt), str(pr)
        per_gt[gt]["total"] += 1
        if gt == pr:
            per_gt[gt]["correct"] += 1
        else:
            wrong_pairs[(gt, pr)] += 1

    return dict(per_gt), wrong_pairs


def rows_to_csv(
    per_gt: Dict[str, Dict[str, int]], out_path: str, min_samples: int = 1
) -> List[Tuple[str, int, int, float]]:
    """返回排序后的列表 (gt_class, total, correct, acc)，并写 CSV。"""
    rows: List[Tuple[str, int, int, float]] = []
    for cls, st in sorted(per_gt.items()):
        t, c = st["total"], st["correct"]
        if t < min_samples:
            continue
        acc = c / t if t else 0.0
        rows.append((cls, t, c, acc))
    rows.sort(key=lambda x: x[3])  # 按准确率升序

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gt_class", "num_samples", "num_correct", "accuracy"])
        for cls, t, c, acc in rows:
            w.writerow([cls, t, c, f"{acc:.6f}"])
    return rows


def save_confusion_pairs(wrong_pairs: Counter, out_path: str, top_k: int = 50) -> None:
    pairs = wrong_pairs.most_common(top_k)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gt_class", "pred_class", "count"])
        for (gt, pr), cnt in pairs:
            w.writerow([gt, pr, cnt])


def plot_per_class_accuracy(
    rows: List[Tuple[str, int, int, float]],
    out_png: str,
    title: str = "Per-class accuracy (GT class)",
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """rows 已按准确率排序；画横向条形图。"""
    if not HAS_MPL or not rows:
        return
    if figsize is None:
        figsize = (10.0, max(8.0, len(rows) * 0.22))
    classes = [r[0] for r in rows]
    accs = [r[3] for r in rows]
    y = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=figsize)
    colors = ["#2ecc71" if a >= 0.8 else "#f39c12" if a >= 0.5 else "#e74c3c" for a in accs]
    ax.barh(y, accs, color=colors, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("Accuracy")
    ax.set_title(title)
    ax.set_xlim(0, 1.05)
    ax.axvline(0.5, color="gray", linestyle="--", alpha=0.5)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()


def plot_best_worst(
    rows_sorted_low_to_high: List[Tuple[str, int, int, float]],
    out_png: str,
    n: int = 15,
) -> None:
    """左：准确率最低的 n 类；右：最高的 n 类（仅统计样本数 > 0 的类）。"""
    if not HAS_MPL or not rows_sorted_low_to_high:
        return
    worst = rows_sorted_low_to_high[:n]
    best = list(reversed(rows_sorted_low_to_high[-n:])) if len(rows_sorted_low_to_high) >= n else list(
        reversed(rows_sorted_low_to_high)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, max(6, n * 0.35)))

    def draw(ax, block: List[Tuple[str, int, int, float]], title: str):
        labels = [f"{c} (n={t})" for c, t, _, _ in block]
        accs = [b[3] for b in block]
        y = np.arange(len(block))
        ax.barh(y, accs, color="#e74c3c" if "Worst" in title else "#2ecc71")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Accuracy")
        ax.set_title(title)

    draw(axes[0], worst, f"Worst {len(worst)} classes (by accuracy)")
    draw(axes[1], best, f"Best {len(best)} classes (by accuracy)")
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="可视化 stage0 物体分类按类效果")
    ap.add_argument(
        "--input",
        type=str,
        default="/public/home/xiaojw2025/Data/sgcls_results/stage0_acc_object_class_results.json",
        help="stage0_object_class_results.json 路径",
    )
    ap.add_argument(
        "--output_dir",
        type=str,
        default="./stage0_object_class_vis",
        help="输出目录（CSV + figures）",
    )
    ap.add_argument(
        "--min_samples",
        type=int,
        default=1,
        help="条形图只包含 GT 样本数 >= 该值的类（默认不过滤）",
    )
    ap.add_argument(
        "--top_confusion",
        type=int,
        default=50,
        help="混淆对 CSV 保留前 K 条错误 (gt->pred)",
    )
    ap.add_argument(
        "--best_worst_n",
        type=int,
        default=15,
        help="best/worst 对比图每侧展示的类数量",
    )
    args = ap.parse_args()

    preds = load_predictions(args.input)
    per_gt, wrong_pairs = aggregate_per_class(preds)

    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "per_class_stats.csv")
    rows = rows_to_csv(per_gt, csv_path, min_samples=1)
    print(f"已写入每类统计: {csv_path} （共 {len(rows)} 个 GT 类）")

    conf_path = os.path.join(out_dir, "confusion_top_pairs.csv")
    save_confusion_pairs(wrong_pairs, conf_path, top_k=args.top_confusion)
    print(f"已写入常见错误预测对: {conf_path}")

    # 用于绘图的行（可筛样本数）
    rows_plot = [r for r in rows if r[1] >= args.min_samples]
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    if HAS_MPL:
        plot_per_class_accuracy(
            rows_plot,
            os.path.join(fig_dir, "per_class_accuracy.png"),
            title=f"Per-class accuracy (min_samples={args.min_samples}, n_classes={len(rows_plot)})",
            figsize=(10, max(8, len(rows_plot) * 0.22)),
        )
        print(f"已保存: {fig_dir}/per_class_accuracy.png")

        plot_best_worst(rows_plot, os.path.join(fig_dir, "best_worst_classes.png"), n=args.best_worst_n)
        print(f"已保存: {fig_dir}/best_worst_classes.png")
    else:
        print("未安装 matplotlib，跳过 PNG 绘图。可 pip install matplotlib numpy")

    # 终端摘要
    if rows:
        accs = [r[3] for r in rows]
        print("\n=== 摘要 ===")
        print(f"总物体数: {sum(p['total'] for p in per_gt.values())}")
        print(f"整体 Top-1 准确率: {sum(r[2] for r in rows) / sum(r[1] for r in rows):.4f}")
        print(f"按类准确率: min={min(accs):.4f}, max={max(accs):.4f}, mean={sum(accs)/len(accs):.4f}")
        print("准确率最低的 5 个类:")
        for r in rows[:5]:
            print(f"  {r[0]:24s}  acc={r[3]:.3f}  (n={r[1]})")
        print("准确率最高的 5 个类:")
        for r in rows[-5:][::-1]:
            print(f"  {r[0]:24s}  acc={r[3]:.3f}  (n={r[1]})")


if __name__ == "__main__":
    main()
