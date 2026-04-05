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
    负样本为其余 49 个谓词的单句探针（--probe-template）。

多正样本（与推理 predicate_probe_templates.json 对齐）:
  --predicate-templates-json path/to/predicate_probe_templates.json
    按当前谓词读取 JSON 中 templates[predicate]（无则用 default_templates），
    每个模板句一条 positive_messages；需能解析出 VG150 谓词（predicate 字段或 positive 句式）。

训练时请配合 INFONCE_HARD_NEGATIVES=49 与 INFONCE_USE_BATCH=False
（见 examples/train/embedding/qwen3/qwen3_vl_emb_text_tt.sh）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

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


def load_positive_probe_lines_from_json(json_path: str, predicate: str) -> List[str]:
    """与推理侧 predicate_probe_templates 一致：逐谓词 templates，否则 default_templates。"""
    default_single = ["The subject is {predicate} the object."]
    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    defaults = cfg.get("default_templates") or default_single
    per = cfg.get("templates") or {}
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
    seen = set()
    out: List[str] = []
    for s in lines:
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out if out else [f"The subject is {predicate} the object."]


def row_to_swift(
    obj: Dict[str, Any],
    *,
    predicate_full_negatives: bool = False,
    probe_template: str = "The subject is {predicate} the object.",
    predicate_templates_json: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    q = obj.get("query")
    if not isinstance(q, str) or not q.strip():
        return None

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

    use_templates = bool(predicate_templates_json and os.path.isfile(predicate_templates_json))
    if use_templates:
        if not gt or gt not in VG150_PREDICATES:
            return None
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
        if not gt or gt not in VG150_PREDICATES:
            return None
        negs_text: List[str] = []
        for pred in VG150_PREDICATES:
            if pred == gt:
                continue
            negs_text.append(_probe_sentence(pred, probe_template))
        if len(negs_text) != 49:
            return None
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
    args = ap.parse_args()

    n_in = n_out = n_skip = n_skip_bad_pred = 0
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
            swift = row_to_swift(
                obj,
                predicate_full_negatives=args.predicate_full_negatives,
                probe_template=args.probe_template,
                predicate_templates_json=args.predicate_templates_json,
            )
            if swift is None:
                n_skip += 1
                if args.predicate_full_negatives or args.predicate_templates_json:
                    n_skip_bad_pred += 1
                continue
            fout.write(json.dumps(swift, ensure_ascii=False) + "\n")
            n_out += 1
            if n_out % 10000 == 0:
                print(f"  converted {n_out} ...", flush=True)

    print(f"done: read {n_in} lines, wrote {n_out}, skipped {n_skip} -> {args.output}")
    if (args.predicate_full_negatives or args.predicate_templates_json) and n_skip_bad_pred:
        print(
            f"  (skipped rows, e.g. missing predicate / not in VG150 / no templates file): {n_skip_bad_pred}",
            file=sys.stderr,
        )
    return 0 if n_out else 1


if __name__ == "__main__":
    raise SystemExit(main())
