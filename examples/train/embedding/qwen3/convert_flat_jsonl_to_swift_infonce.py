#!/usr/bin/env python3
"""
将 OpenRLHF datamaker 生成的扁平 JSONL（query / positive / 可选 negatives）
转为 ms-swift Embedding InfoNCE 所需格式（messages + positive_messages）。

输入行示例:
  {"query": "...", "positive": "The subject is on the object.", "negatives": ["..."]}

输出行示例:
  {"messages": [{"role": "user", "content": "..."}],
   "positive_messages": [[{"role": "user", "content": "..."}], ...],  # 可多组：多正样本探针
   "negative_messages": [[{"role": "user", "content": "neg1"}], ...]  # 可选
}

VG150 50 类谓词、全负例模式（与 predict_scene_graph_recall_stage3 标签空间一致）:
  --predicate-full-negatives
    每行用字段 predicate（或从 positive 句解析）确定 GT 谓词，
    负样本默认为其余 49 个谓词各 1 句（--probe-template）；
    加 --predicate-negatives-all-templates 且提供 --predicate-templates-json 时，
    为其余 49 谓词各展开 JSON 内全部探针句（含 family_templates）。

多正样本（与推理 predicate_probe_templates.json 对齐）:
  --predicate-templates-json path/to/predicate_probe_templates.json
    默认按当前谓词读取 JSON 中 templates[predicate]（无则用 default_templates），
    每个模板句一条 positive_messages；需能解析出 VG150 谓词（predicate 字段或 positive 句式）。
  --positive-basic-probe-only
    在已提供 JSON 时仍只使用单条正例：--probe-template 格式（默认 The subject is {predicate} the object.），
    不展开 JSON 多模板；负例若启用全模板仍从该 JSON 读取。

全负例 + 每错谓词多模板（与 Stage3 load_predicate_template_lists 一致）:
  --predicate-full-negatives --predicate-templates-json ... --predicate-negatives-all-templates
    对其余 49 个谓词各展开 JSON 中全部探针句（含 relation_families + family_templates），
    每条一句 negative_messages。转换结束会写出 <output>.infonce_meta.json，其中 hard_negatives
    为 padding 后的统一负例条数；训练时应用该值设置 INFONCE_HARD_NEGATIVES（见 qwen3_vl_emb_text_tt.sh）。

  训练显存 OOM 时：可加 --predicate-negatives-max-per-predicate M（每错谓词最多 M 条）、
  --predicate-negatives-max-total T（合并后随机子采样至多 T 条，seed 依赖 query）；二者可联用。

仅 49 条单句负例（默认与 --predicate-full-negatives 组合）:
  训练时请配合 INFONCE_HARD_NEGATIVES=49 与 INFONCE_USE_BATCH=False
（见 examples/train/embedding/qwen3/qwen3_vl_emb_text_tt.sh）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Query 段落提取（与推理侧 predict_scene_graph_recall_stage3 对齐）
# ---------------------------------------------------------------------------
_COT_RE = {
    "ve": re.compile(r"<VISUAL_EVIDENCE>(.*?)</VISUAL_EVIDENCE>", re.DOTALL | re.IGNORECASE),
    "rt": re.compile(r"<REASONING_THINKING>(.*?)</REASONING_THINKING>", re.DOTALL | re.IGNORECASE),
    "fs": re.compile(r"<FINAL_SUMMARY>(.*?)(?:</FINAL_SUMMARY>|$)", re.DOTALL | re.IGNORECASE),
}

QUERY_SEGMENT_CHOICES = ("full", "visual_evidence", "ve_summary", "final_summary")


def extract_query_segment(full_query: str, segment: str) -> str:
    """从 CoT 全文中提取指定段落，与推理代码保持一致。

    segment:
      full             — 原始全文
      visual_evidence  — 仅 VISUAL_EVIDENCE（推荐：不含谓词名，迫使模型学语义匹配）
      ve_summary       — VISUAL_EVIDENCE + FINAL_SUMMARY
      final_summary    — 仅 FINAL_SUMMARY
    找不到对应标签时 fallback 到全文。
    """
    if segment == "full":
        return full_query.strip()
    parts: List[str] = []
    if segment in ("visual_evidence", "ve_summary"):
        m = _COT_RE["ve"].search(full_query)
        if m and m.group(1).strip():
            parts.append(m.group(1).strip())
    if segment in ("ve_summary", "final_summary"):
        m = _COT_RE["fs"].search(full_query)
        if m and m.group(1).strip():
            parts.append(m.group(1).strip())
    return "\n".join(parts) if parts else full_query.strip()

# 与 examples/infer/ov_sgg/predict_scene_graph_recall_stage3.py 中 PREDICATES 顺序一致（50 类）
VG150_PREDICATES: List[str] = [
    "above",
    "across",
    "against",
    "along",
    "and",
    "at",
    "attached to",
    "behind",
    "belonging to",
    "between",
    "carrying",
    "covered in",
    "covering",
    "eating",
    "flying in",
    "for",
    "from",
    "growing on",
    "hanging from",
    "has",
    "holding",
    "in",
    "in front of",
    "laying on",
    "looking at",
    "lying on",
    "made of",
    "mounted on",
    "near",
    "of",
    "on",
    "on back of",
    "over",
    "painted on",
    "parked on",
    "part of",
    "playing",
    "riding",
    "says",
    "sitting on",
    "standing on",
    "to",
    "under",
    "using",
    "walking in",
    "walking on",
    "watching",
    "wearing",
    "wears",
    "with",
]

_PRED_FROM_POSITIVE_RE = re.compile(
    r"the\s+subject\s+is\s+(.+?)\s+the\s+object",
    re.IGNORECASE | re.DOTALL,
)


def _predicate_from_positive(positive: str) -> Optional[str]:
    m = _PRED_FROM_POSITIVE_RE.search(positive.strip())
    if not m:
        return None
    return m.group(1).strip()


def _probe_sentence(predicate: str, template: str) -> str:
    return template.format(predicate=predicate).strip()


def _lines_for_predicate_from_cfg(
    cfg: Dict[str, Any],
    predicate: str,
    *,
    use_predicate_level_families: bool = True,
) -> List[str]:
    """由已解析的 templates JSON 对象生成某谓词探针句列表（无磁盘 I/O）。"""
    default_single = ["The subject is {predicate} the object."]
    defaults = cfg.get("default_templates") or default_single
    per = cfg.get("templates") or {}

    pred_to_family: Dict[str, str] = {}
    if use_predicate_level_families:
        for fam, plist in (cfg.get("relation_families") or {}).items():
            if not isinstance(plist, list):
                continue
            for pred in plist:
                pred_to_family[str(pred).strip()] = str(fam).strip()
    family_templates = (cfg.get("family_templates") or {}) if use_predicate_level_families else {}

    lines: List[str] = []
    if predicate in per and isinstance(per[predicate], list) and len(per[predicate]) > 0:
        for raw in per[predicate]:
            s = str(raw).strip()
            if "{predicate}" in s:
                s = s.replace("{predicate}", predicate)
            lines.append(s)
    else:
        for t in defaults:
            lines.append(str(t).format(predicate=predicate).strip())

    fam = pred_to_family.get(predicate)
    if fam and fam in family_templates and isinstance(family_templates[fam], list):
        for raw in family_templates[fam]:
            s = str(raw).strip()
            if "{predicate}" in s:
                s = s.replace("{predicate}", predicate)
            lines.append(s)

    seen = set()
    out: List[str] = []
    for s in lines:
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out if out else [f"The subject is {predicate} the object."]


def build_probe_lines_by_predicate(json_path: str) -> Dict[str, List[str]]:
    """只读一次 JSON，为 VG150 全部谓词预计算探针句（避免每行重复 open/json.load）。"""
    default_single = ["The subject is {predicate} the object."]
    if not json_path or not os.path.isfile(json_path):
        return {p: [t.format(predicate=p) for t in default_single] for p in VG150_PREDICATES}
    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return {p: _lines_for_predicate_from_cfg(cfg, p, use_predicate_level_families=True) for p in VG150_PREDICATES}


def _effective_predicate_line_counts(
    probe_lines_by_pred: Dict[str, List[str]],
    max_per_predicate: Optional[int],
) -> List[int]:
    """每个谓词参与负例展开时的条数（可先按 max_per_predicate 截断）。"""
    lens: List[int] = []
    for p in VG150_PREDICATES:
        n = len(probe_lines_by_pred[p])
        if max_per_predicate is not None:
            n = min(n, max_per_predicate)
        lens.append(n)
    return lens


def _template_negative_bounds_capped(
    probe_lines_by_pred: Dict[str, List[str]],
    max_per_predicate: Optional[int],
    max_total: Optional[int],
) -> Tuple[int, int, int]:
    """
    全模板负例（可先按谓词截断、再按 max_total 子采样）的理论条数界与 padding 目标。
    未 padding 条数 N(gt) = sum_eff - eff[gt]，其中 sum_eff = sum(eff)，eff[p] 为每谓词有效条数。
    max_gt N(gt) = sum_eff - min(eff)，min_gt N(gt) = sum_eff - max(eff)。
    若再限制 max_total，则单样本负例条数 <= min(max_total, sum_eff - min(eff))，取 pad_to 为该上界。
    返回 (min_unpadded_disp, max_unpadded_disp, pad_to)；disp 在存在 max_total 时为 min(T, 理论界)。
    """
    lens = _effective_predicate_line_counts(probe_lines_by_pred, max_per_predicate)
    s = sum(lens)
    mn_l, mx_l = min(lens), max(lens)
    raw_max = s - mn_l
    raw_min = s - mx_l
    if max_total is None:
        return raw_min, raw_max, raw_max
    pad_to = min(max_total, raw_max)
    return min(max_total, raw_min), min(max_total, raw_max), pad_to


def load_predicate_probe_lines_from_json(
    json_path: str,
    predicate: str,
    *,
    use_predicate_level_families: bool = True,
) -> List[str]:
    """
    与 predict_scene_graph_recall_stage3.load_predicate_template_lists 合并规则一致：
    templates[predicate]（或 default_templates）+ 可选 relation_families / family_templates。
    """
    default_single = ["The subject is {predicate} the object."]
    if not json_path or not os.path.isfile(json_path):
        return [t.format(predicate=predicate) for t in default_single]
    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return _lines_for_predicate_from_cfg(cfg, predicate, use_predicate_level_families=use_predicate_level_families)


def load_positive_probe_lines_from_json(json_path: str, predicate: str) -> List[str]:
    """与推理侧 predicate_probe_templates 一致（含 level families）。"""
    return load_predicate_probe_lines_from_json(json_path, predicate, use_predicate_level_families=True)


def _subsample_negatives_stable(negs_text: List[str], max_total: int, stable_key: str) -> List[str]:
    """可复现子采样，避免全量负例句列表过大导致训练 OOM。"""
    if len(negs_text) <= max_total:
        return negs_text
    seed = int(hashlib.sha256(stable_key.encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed)
    return rng.sample(negs_text, max_total)


def _full_negative_probe_texts(
    gt: str,
    *,
    predicate_negatives_all_templates: bool,
    probe_template: str,
    predicate_templates_json: Optional[str],
    probe_lines_by_pred: Optional[Dict[str, List[str]]] = None,
    negatives_max_per_predicate: Optional[int] = None,
    negatives_max_total: Optional[int] = None,
    stable_key: str = "",
) -> Optional[List[str]]:
    """VG150 全负例：49 个错谓词；单句模板或 JSON 中每谓词全部探针句。"""
    if not gt or gt not in VG150_PREDICATES:
        return None
    if predicate_negatives_all_templates:
        if probe_lines_by_pred is not None:
            negs_text: List[str] = []
            for pred in VG150_PREDICATES:
                if pred == gt:
                    continue
                lines = list(probe_lines_by_pred.get(pred, []))
                if negatives_max_per_predicate is not None:
                    lines = lines[:negatives_max_per_predicate]
                negs_text.extend(lines)
            if not negs_text:
                return None
            if negatives_max_total is not None and len(negs_text) > negatives_max_total:
                key = stable_key or gt
                negs_text = _subsample_negatives_stable(negs_text, negatives_max_total, key)
            return negs_text
        if not predicate_templates_json or not os.path.isfile(predicate_templates_json):
            return None
        negs_text = []
        for pred in VG150_PREDICATES:
            if pred == gt:
                continue
            lines = load_predicate_probe_lines_from_json(predicate_templates_json, pred)
            if negatives_max_per_predicate is not None:
                lines = lines[:negatives_max_per_predicate]
            negs_text.extend(lines)
        if not negs_text:
            return None
        if negatives_max_total is not None and len(negs_text) > negatives_max_total:
            key = stable_key or gt
            negs_text = _subsample_negatives_stable(negs_text, negatives_max_total, key)
        return negs_text
    negs_text = []
    for pred in VG150_PREDICATES:
        if pred == gt:
            continue
        negs_text.append(_probe_sentence(pred, probe_template))
    if len(negs_text) != 49:
        return None
    return negs_text


def _pad_negative_texts(texts: List[str], target_n: int) -> List[str]:
    if len(texts) > target_n:
        return texts[:target_n]
    if not texts:
        raise ValueError("negative texts empty, cannot pad")
    out = list(texts)
    fill = texts[-1]
    while len(out) < target_n:
        out.append(fill)
    return out


def row_to_swift(
    obj: Dict[str, Any],
    *,
    predicate_full_negatives: bool = False,
    predicate_negatives_all_templates: bool = False,
    probe_template: str = "The subject is {predicate} the object.",
    predicate_templates_json: Optional[str] = None,
    negative_pad_to: Optional[int] = None,
    probe_lines_by_pred: Optional[Dict[str, List[str]]] = None,
    negatives_max_per_predicate: Optional[int] = None,
    negatives_max_total: Optional[int] = None,
    positive_basic_probe_only: bool = False,
    positive_anchor_only: bool = False,
    query_segment: str = "full",
) -> Optional[Dict[str, Any]]:
    q = obj.get("query")
    if not isinstance(q, str) or not q.strip():
        return None

    q = extract_query_segment(q, query_segment)

    p = obj.get("positive")
    if isinstance(p, str):
        p = p.strip()
    else:
        p = ""

    gt = obj.get("predicate")
    if isinstance(gt, str):
        gt = gt.strip()
    else:
        gt = None
    if not gt and p:
        gt = _predicate_from_positive(p)

    has_json_cache = probe_lines_by_pred is not None
    has_json_path = bool(predicate_templates_json and os.path.isfile(predicate_templates_json))

    if positive_anchor_only:
        # 针对推理取 max 优化：仅用每谓词的第一条（最具辨别力的）模板作为正例锚点。
        # 推理时 max-over-templates 只取最佳，训练聚焦于让该锚点尽可能贴近 query。
        if not gt or gt not in VG150_PREDICATES:
            return None
        anchor = None
        if probe_lines_by_pred is not None:
            lines = probe_lines_by_pred.get(gt)
            if lines:
                anchor = lines[0]
        elif has_json_path:
            lines = load_positive_probe_lines_from_json(predicate_templates_json, gt)
            if lines:
                anchor = lines[0]
        if not anchor:
            anchor = _probe_sentence(gt, probe_template)
        positive_blocks = [[{"role": "user", "content": anchor}]]
    elif positive_basic_probe_only:
        if not gt or gt not in VG150_PREDICATES:
            return None
        positive_blocks = [[{"role": "user", "content": _probe_sentence(gt, probe_template)}]]
    elif has_json_cache or has_json_path:
        if not gt or gt not in VG150_PREDICATES:
            return None
        if probe_lines_by_pred is not None:
            probe_lines = probe_lines_by_pred.get(gt)
            if not probe_lines:
                return None
        else:
            probe_lines = load_positive_probe_lines_from_json(predicate_templates_json, gt)
        positive_blocks = [[{"role": "user", "content": s}] for s in probe_lines]
    else:
        if not p:
            return None
        positive_blocks = [[{"role": "user", "content": p}]]

    out: Dict[str, Any] = {
        "messages": [{"role": "user", "content": q.strip()}],
        "positive_messages": positive_blocks,
    }

    if predicate_full_negatives:
        negs_text = _full_negative_probe_texts(
            gt,
            predicate_negatives_all_templates=predicate_negatives_all_templates,
            probe_template=probe_template,
            predicate_templates_json=predicate_templates_json,
            probe_lines_by_pred=probe_lines_by_pred,
            negatives_max_per_predicate=negatives_max_per_predicate,
            negatives_max_total=negatives_max_total,
            stable_key=q.strip(),
        )
        if negs_text is None:
            return None
        if negative_pad_to is not None:
            negs_text = _pad_negative_texts(negs_text, negative_pad_to)
        out["negative_messages"] = [[{"role": "user", "content": t}] for t in negs_text]

    negs = obj.get("negatives")
    if not predicate_full_negatives and isinstance(negs, list) and negs:
        blocks: List[List[Dict[str, str]]] = []
        for n in negs:
            if isinstance(n, str) and n.strip():
                blocks.append([{"role": "user", "content": n.strip()}])
        if blocks:
            out["negative_messages"] = blocks
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", "-i", required=True, help="扁平 JSONL（query, positive）")
    ap.add_argument("--output", "-o", required=True, help="输出 swift InfoNCE JSONL")
    ap.add_argument(
        "--predicate-full-negatives",
        action="store_true",
        help="负样本固定为 VG150 中除 GT 外 49 个谓词探针句（需 predicate 字段或与 positive 同句式）",
    )
    ap.add_argument(
        "--probe-template",
        default="The subject is {predicate} the object.",
        help="仅用于 49 个负例谓词的单句模板（需含 {predicate}）；正例多模板由 --predicate-templates-json 提供",
    )
    ap.add_argument(
        "--predicate-templates-json",
        default=None,
        help="谓词多模板 JSON（如 examples/infer/ov_sgg/predicate_probe_templates.json），按 GT 谓词展开多条 positive_messages",
    )
    ap.add_argument(
        "--positive-basic-probe-only",
        action="store_true",
        help="正例不用 JSON 多模板，仅一条 --probe-template（默认 The subject is {predicate} the object.）；仍可用于全模板负例",
    )
    ap.add_argument(
        "--positive-anchor-only",
        action="store_true",
        help="针对推理 max-over-templates 优化：每谓词仅用第一条特定模板作为正例锚点（最有区分力的自然表述），"
        "推理取 max 只需最佳模板足够近，训练用单条聚焦梯度。优先级高于 --positive-basic-probe-only",
    )
    ap.add_argument(
        "--query-segment",
        choices=QUERY_SEGMENT_CHOICES,
        default="full",
        help="从 CoT 全文提取指定段落作为 query（full=全文, visual_evidence=仅 VE 段, "
        "ve_summary=VE+FS）。推荐 visual_evidence：不含谓词名、迫使模型学语义匹配，与推理侧对齐",
    )
    ap.add_argument(
        "--predicate-negatives-all-templates",
        action="store_true",
        help="与 --predicate-full-negatives 及 --predicate-templates-json 联用：49 个错谓词各展开 JSON 内全部探针句（含 family_templates）为负例，并 padding 至全局最长；写出 .infonce_meta.json",
    )
    ap.add_argument(
        "--predicate-negatives-max-per-predicate",
        type=int,
        default=None,
        metavar="M",
        help="全模板负例：每个错谓词最多取 M 条模板（先截断再合并，显著降低 N）",
    )
    ap.add_argument(
        "--predicate-negatives-max-total",
        type=int,
        default=None,
        metavar="T",
        help="全模板负例：合并后对负例句做可复现随机子采样，至多 T 条（推荐 256–1024 缓解训练 OOM）",
    )
    args = ap.parse_args()

    for _flag, _val in (
        ("--predicate-negatives-max-per-predicate", args.predicate_negatives_max_per_predicate),
        ("--predicate-negatives-max-total", args.predicate_negatives_max_total),
    ):
        if _val is not None and _val < 1:
            print(f"ERROR: {_flag} 须为 >=1 的整数", file=sys.stderr)
            return 2

    if args.predicate_negatives_all_templates:
        if not args.predicate_full_negatives:
            print("ERROR: --predicate-negatives-all-templates 需要同时指定 --predicate-full-negatives", file=sys.stderr)
            return 2
        if not args.predicate_templates_json or not os.path.isfile(args.predicate_templates_json):
            print(
                "ERROR: --predicate-negatives-all-templates 需要有效的 --predicate-templates-json",
                file=sys.stderr,
            )
            return 2

    probe_lines_by_pred: Optional[Dict[str, List[str]]] = None
    if args.predicate_templates_json and os.path.isfile(args.predicate_templates_json):
        print(
            f"  预加载谓词模板（单次读盘）: {args.predicate_templates_json}",
            file=sys.stderr,
            flush=True,
        )
        probe_lines_by_pred = build_probe_lines_by_predicate(args.predicate_templates_json)
        _lens = [len(probe_lines_by_pred[p]) for p in VG150_PREDICATES]
        print(
            f"  已缓存 VG150 探针行数: min={min(_lens)} max={max(_lens)}",
            file=sys.stderr,
            flush=True,
        )

    max_neg_unpadded = 49
    min_neg_unpadded = 49
    meta_pad_to: Optional[int] = None
    if args.predicate_full_negatives and args.predicate_negatives_all_templates:
        if probe_lines_by_pred is None:
            print("ERROR: --predicate-negatives-all-templates 需要有效的 --predicate-templates-json", file=sys.stderr)
            return 2
        min_neg_unpadded, max_neg_unpadded, meta_pad_to = _template_negative_bounds_capped(
            probe_lines_by_pred,
            args.predicate_negatives_max_per_predicate,
            args.predicate_negatives_max_total,
        )
        cap_msg = ""
        if args.predicate_negatives_max_per_predicate is not None:
            cap_msg += f", 每谓词≤{args.predicate_negatives_max_per_predicate}"
        if args.predicate_negatives_max_total is not None:
            cap_msg += f", 总计≤{args.predicate_negatives_max_total}"
        print(
            f"  全模板负例（解析式界{cap_msg}）: 理论 unpadded min≈{min_neg_unpadded} max≈{max_neg_unpadded}，padding 至 {meta_pad_to}",
            file=sys.stderr,
            flush=True,
        )

    if args.positive_anchor_only and args.positive_basic_probe_only:
        print("WARN: --positive-anchor-only 与 --positive-basic-probe-only 同时指定，anchor 优先", file=sys.stderr)

    if args.query_segment != "full":
        print(f"  Query 段落提取: {args.query_segment}", file=sys.stderr, flush=True)
    if args.positive_anchor_only:
        print("  正例模式: anchor-only（每谓词第一条特定模板，针对推理 max 优化）", file=sys.stderr, flush=True)

    def _convert_one(obj: Dict[str, Any], *, negative_pad_to: Optional[int]) -> Optional[Dict[str, Any]]:
        return row_to_swift(
            obj,
            predicate_full_negatives=args.predicate_full_negatives,
            predicate_negatives_all_templates=args.predicate_negatives_all_templates,
            probe_template=args.probe_template,
            predicate_templates_json=args.predicate_templates_json,
            negative_pad_to=negative_pad_to,
            probe_lines_by_pred=probe_lines_by_pred,
            negatives_max_per_predicate=args.predicate_negatives_max_per_predicate,
            negatives_max_total=args.predicate_negatives_max_total,
            positive_basic_probe_only=args.positive_basic_probe_only,
            positive_anchor_only=args.positive_anchor_only,
            query_segment=args.query_segment,
        )

    n_in = n_out = n_skip = n_skip_bad_pred = 0
    meta_path = args.output + ".infonce_meta.json"
    print("  单遍转换中…", file=sys.stderr, flush=True)
    _progress_every = 2000
    with open(args.input, encoding="utf-8") as fin, open(args.output, "w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            n_in += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"skip line {line_no}: JSON error: {e}", file=sys.stderr)
                n_skip += 1
                continue
            if not isinstance(obj, dict):
                n_skip += 1
                continue
            pad_to = meta_pad_to if args.predicate_negatives_all_templates else None
            swift = _convert_one(obj, negative_pad_to=pad_to)
            if swift is None:
                n_skip += 1
                if args.predicate_full_negatives or args.predicate_templates_json:
                    n_skip_bad_pred += 1
                continue
            fout.write(json.dumps(swift, ensure_ascii=False) + "\n")
            n_out += 1
            if n_out == 1:
                print("  首条样本已写出，继续处理…", flush=True, file=sys.stderr)
            elif n_out % _progress_every == 0:
                print(f"  converted {n_out} ...", flush=True, file=sys.stderr)

    if args.predicate_full_negatives:
        hn = meta_pad_to if args.predicate_negatives_all_templates else 49
        meta = {
            "hard_negatives": hn,
            "predicate_negatives_mode": "all_template_lines" if args.predicate_negatives_all_templates else "49_single",
            "min_negatives_unpadded": min_neg_unpadded if args.predicate_negatives_all_templates else 49,
            "max_negatives_unpadded": max_neg_unpadded if args.predicate_negatives_all_templates else 49,
            "padded_to_max": bool(args.predicate_negatives_all_templates),
            "negatives_max_per_predicate": args.predicate_negatives_max_per_predicate,
            "negatives_max_total": args.predicate_negatives_max_total,
            "positive_basic_probe_only": bool(args.positive_basic_probe_only),
        }
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, ensure_ascii=False, indent=2)
        print(f"  wrote InfoNCE meta: {meta_path} (INFONCE_HARD_NEGATIVES={hn})", file=sys.stderr)

    print(f"done: read {n_in} lines, wrote {n_out}, skipped {n_skip} -> {args.output}")
    if (args.predicate_full_negatives or args.predicate_templates_json) and n_skip_bad_pred:
        print(
            f"  (skipped rows, e.g. missing predicate / not in VG150 / no templates file): {n_skip_bad_pred}",
            file=sys.stderr,
        )
    return 0 if n_out else 1


if __name__ == "__main__":
    raise SystemExit(main())
