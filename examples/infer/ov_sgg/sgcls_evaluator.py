"""
SGCLS 场景图评估器 - 解决组合爆炸问题

此脚本实现完整的 SGCLS 设置下的场景图评估：
1. 加载物体分类结果（默认 Top-1 类别；可与 Stage0 的 ``score_dict`` 对齐）
2. 加载关系预测结果（默认每个 pair 只保留 **相似度最高的一条谓词** Top-1）
3. 物体 ID 与 Stage3 对齐：物体 JSON 常为 ``{image_id}_{局部id}``，关系 JSON 为图内局部 id，本脚本自动拼复合键查找
4. 计算 triple_score = rel_score × subj_obj_score × obj_obj_score
5. 计算 Recall@K / Mean Recall@K，**All / Base / Novel**（按 VG150 **GT 谓词** 的 base-novel 划分，与 ``evaluate_stage3_ovsgg.py`` 一致）
6. 默认 ``--ks 50 100``；指标含 micro R@K、mR@K 及各子集

**SGCLS 命中定义（默认）**：在 GT 框与物体 id 已固定前提下，预测的
``(subject_class, predicate, object_class)`` 与 GT 中该 ``(subject_id, object_id)``
上的 ``(class_name, predicate, class_name)`` 完全一致才算命中。
加 ``--relaxed_triplet`` 时退化为仅判断 GT 上是否存在该 ``(subj, obj, 谓词)``（旧行为，非标准 SGCLS）。

关键设计（避免组合爆炸）：
- 默认 Top-1 物体类 × Top-1 谓词（每 pair 一条三元组候选）；可选 ``--obj_topk``>1 做 Top-K×Top-K 扩展

默认路径（可直接 ``python sgcls_evaluator.py``）：
- GT：VG150 ``test_2000_images.json``
- 物体：同目录 ``object_class_recall_results.json``（predict_object_class_recall 默认输出）
- 关系：同目录 ``scene_graph_recall_stage3_results.json``（请将 Stage3 输出拷到此名或 ``--rel_file`` 指定）
- 写出：同目录 ``sgcls_evaluation_results.json``
"""

import json
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Any, Optional
import os

# ==================== 默认路径（与同目录 predict_object_class_recall / stage3 管线对齐）====================
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DATASET_DIR = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150"
# GT：VG150 测试集（与 predict_object_class_recall.py 默认一致）
DEFAULT_INPUT_FILE = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_5000_images.json"
# 物体分类：predict_object_class_recall.py 默认输出
DEFAULT_OBJ_FILE = "/public/home/xiaojw2025/Data/sgcls_results/stage0_5000_acc_object_class_results.json"
# 关系：predict_scene_graph_recall_stage3.py 等输出的 per_image_* 候选；默认放在本目录便于一键评测
DEFAULT_REL_FILE = "/public/home/xiaojw2025/Data/stage3/qwen3vl_qwen3vlemb_4b_5000_alltop1_v2_level.json"
# 评估结果写出位置
DEFAULT_OUTPUT_FILE = os.path.join(_SCRIPT_DIR, "sgcls_evaluation_results.json")

# 与 evaluate_stage3_ovsgg.py / ACC vg150_predicate_split 一致（VG150 50 谓词 base-novel）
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
ALL_PREDICATE_NAMES = sorted(PREDICATE_CATEGORY_MAPPING.keys())
NUM_PREDICATES = len(ALL_PREDICATE_NAMES)
NUM_BASE_PREDICATES = sum(1 for p in ALL_PREDICATE_NAMES if PREDICATE_CATEGORY_MAPPING[p] == "base")
NUM_NOVEL_PREDICATES = NUM_PREDICATES - NUM_BASE_PREDICATES


def _predicate_split_label(predicate: str) -> str:
    """GT 谓词名 -> base / novel（未知谓词按 base，与 Stage3 脚本一致）。"""
    if predicate is None:
        return "base"
    return PREDICATE_CATEGORY_MAPPING.get(str(predicate).strip(), "base")


def _class_eq(pred: str, gt: Optional[str]) -> bool:
    """VG150 类别名与 score_dict 键一致时直接字符串匹配（去首尾空白）。"""
    if gt is None or pred is None:
        return False
    return str(pred).strip() == str(gt).strip()


def composite_obj_key(image_id: str, local_obj_id: Any) -> str:
    """
    与 ACC / ms-swift 导出一致：物体结果里 obj_id 多为 ``{image_id}_{局部物体id}``，
    关系结果里 subject_id/object_id 多为图内局部 id（0,1,2…）。
    """
    return f"{str(image_id).strip()}_{str(local_obj_id).strip()}"


# ==================== 数据加载模块 ====================

def load_json(path: str) -> Dict:
    """加载 JSON 文件"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_object_predictions(obj_result_file: str, topk: int = 3) -> Dict[str, List[Tuple[str, float]]]:
    """
    从物体分类结果加载每个物体的 Top-K 预测类别
    
    Returns:
        {obj_id: [(class_name, score), ...]}  # 长度=topk，按分数降序
    """
    print(f"📖 加载物体分类结果: {obj_result_file}")
    obj_data = load_json(obj_result_file)
    
    obj_predictions = {}
    
    for pred in obj_data.get('predictions', []):
        obj_id = str(pred.get('obj_id', ''))
        if not obj_id:
            continue
        
        score_dict = pred.get('score_dict', {})
        if not score_dict:
            continue
        
        # 按分数降序排序，取 Top-K
        sorted_scores = sorted(
            score_dict.items(),
            key=lambda x: x[1],
            reverse=True
        )[:topk]
        
        obj_predictions[obj_id] = sorted_scores
    
    print(f"   ✓ 加载了 {len(obj_predictions)} 个物体的 Top-{topk} 预测")
    return obj_predictions


def load_relation_predictions(rel_result_file: str) -> Dict[Tuple[str, str, str], List[Dict]]:
    """
    从关系预测结果加载每个 pair 的谓词；默认对同一 pair 的多条候选取 **相似度 Top-1**。

    Returns:
        {(image_id, subj_id, obj_id): [单条最佳 pred]}  # 长度 1
    """
    print(f"📖 加载关系预测结果: {rel_result_file}")
    rel_data = load_json(rel_result_file)
    
    pair_predictions = defaultdict(list)
    
    # 支持两种格式的输入：
    # 1. Stage1 SGCLS 输出: per_image_candidates
    # 2. Stage3 输出: per_image_all_candidates
    
    if 'per_image_all_candidates' in rel_data:
        candidates_dict = rel_data['per_image_all_candidates']
    elif 'per_image_candidates' in rel_data:
        candidates_dict = rel_data['per_image_candidates']
    else:
        raise ValueError(f"无法识别的关系预测结果格式: {rel_result_file}")
    
    for image_id, candidates in candidates_dict.items():
        # 按 pair 分组
        pair_candidates = defaultdict(list)
        
        for cand in candidates:
            subj_id = str(cand.get('subject_id', ''))
            obj_id = str(cand.get('object_id', ''))
            predicate = cand.get('predicted_predicate', '')
            similarity = cand.get('similarity', 0.0)
            
            if not subj_id or not obj_id:
                continue
            
            pair_key = (str(image_id), subj_id, obj_id)
            pair_candidates[pair_key].append({
                'predicate': predicate,
                'similarity': similarity,
                'has_gt': cand.get('has_gt', False),
                'gt_predicate': cand.get('gt_predicate'),
                'gt_predicates': cand.get('gt_predicates', []),
                'subject': cand.get('subject'),
                'object': cand.get('object'),
            })
        
        # 保存每个 pair 的预测；默认只保留相似度最高的谓词 Top-1（与 alltop1 管线一致）
        for pair_key, preds in pair_candidates.items():
            if not preds:
                continue
            best = max(
                preds,
                key=lambda x: float(x.get("similarity") if x.get("similarity") is not None else 0.0),
            )
            pair_predictions[pair_key] = [best]

    print(f"   ✓ 加载了 {len(pair_predictions)} 个 unique pair 的预测（每 pair 谓词 Top-1）")
    return dict(pair_predictions)


def load_gt_data(input_file: str) -> Tuple[Dict[str, List[Dict]], Dict[str, Dict[str, str]]]:
    """
    加载 GT 关系与每张图上每个物体的 **GT 类别名**（SGCLS 三元组判真必需）。

    Returns:
        gt_relations: {image_id: [relations, ...]}
        gt_obj_class: {image_id: {local_obj_id_str: class_name}}
    """
    print(f"📖 加载 GT 数据: {input_file}")
    data = load_json(input_file)

    gt_relations: Dict[str, List[Dict]] = {}
    gt_obj_class: Dict[str, Dict[str, str]] = {}

    for img_data in data:
        image_id = str(img_data["image_id"])
        gt_obj_class[image_id] = {}
        for obj in img_data.get("objects", []):
            oid = str(obj.get("id", ""))
            if oid:
                gt_obj_class[image_id][oid] = str(obj.get("class_name", "")).strip()
        gt_relations[image_id] = img_data.get("relations", [])

    print(f"   ✓ 加载了 {len(gt_relations)} 张图片的 GT 关系与物体类别")
    return gt_relations, gt_obj_class


# ==================== 组合爆炸解决方案 ====================

def compute_triplet_scores_topk(
    pair_predictions: Dict,
    obj_predictions: Dict[str, List[Tuple[str, float]]],
    gt_relations: Dict[str, List[Dict]],
    gt_obj_class: Dict[str, Dict[str, str]],
    obj_topk: int = 1,
    relaxed_triplet: bool = False,
) -> Dict[str, List[Dict]]:
    """
    计算所有三元组分数。

    策略：Top-K 物体类别 × Top-1 谓词（每 pair 已在加载时取相似度最大的谓词）。

    **SGCLS 判真（默认 strict）**：存在对应 GT 边 ``(subj_id, obj_id, predicate)``，且
    预测的 ``subject_class`` / ``object_class`` 分别等于 GT ``objects`` 中对应 id 的 ``class_name``。
    ``relaxed_triplet=True`` 时仅校验边与谓词（与旧版行为一致，非标准 SGCLS）。
    """
    print(f"\n🔧 计算三元组分数")
    print(f"   物体 Top-K: {obj_topk}；谓词: Top-1 / pair")
    print(
        f"   SGCLS 判真: {'宽松(仅边+谓词)' if relaxed_triplet else '严格(主类+谓词+客类 与 GT 一致)'}"
    )
    
    # 先建立 GT 关系查找表
    gt_lookup = {}  # {(img_id, subj_id, obj_id, pred_class): gt_info}
    for img_id, relations in gt_relations.items():
        for rel in relations:
            subj_id = str(rel.get('subject_id', ''))
            obj_id = str(rel.get('object_id', ''))
            predicate = rel.get('predicate', '')
            key = (str(img_id), subj_id, obj_id, predicate)
            gt_lookup[key] = rel
    
    per_image_triplets = defaultdict(list)
    total_candidates = 0
    
    missing_obj = 0
    for (img_id_raw, subj_id_raw, obj_id_raw), rel_preds in pair_predictions.items():
        img_id = str(img_id_raw)
        subj_id = str(subj_id_raw)
        obj_id = str(obj_id_raw)
        # 复合键与局部键两种查找（与 stage0 JSON 对齐）
        sk = composite_obj_key(img_id, subj_id)
        ok = composite_obj_key(img_id, obj_id)
        subj_candidates = obj_predictions.get(sk) or obj_predictions.get(str(subj_id), [])
        obj_candidates = obj_predictions.get(ok) or obj_predictions.get(str(obj_id), [])

        if not subj_candidates or not obj_candidates:
            missing_obj += 1
            continue
        
        # 只取 Top-K
        subj_candidates = subj_candidates[:obj_topk]
        obj_candidates = obj_candidates[:obj_topk]
        
        # 组合 Top-K × Top-K 类别对
        for subj_cls, subj_score in subj_candidates:
            for obj_cls, obj_score in obj_candidates:
                # 该 pair 的 50 个谓词分数
                for rel_pred in rel_preds:
                    predicate = rel_pred.get("predicate") or rel_pred.get("predicted_predicate") or ""
                    rel_score = float(rel_pred.get("similarity") or 0.0)
                    
                    # 计算三元组分数（RAHP 公式）
                    triple_score = rel_score * subj_score * obj_score
                    
                    gt_key = (img_id, subj_id, obj_id, predicate)
                    has_gt_edge = gt_key in gt_lookup
                    subj_gt_cls = gt_obj_class.get(img_id, {}).get(subj_id)
                    obj_gt_cls = gt_obj_class.get(img_id, {}).get(obj_id)
                    if relaxed_triplet:
                        is_correct = has_gt_edge
                    else:
                        is_correct = (
                            has_gt_edge
                            and _class_eq(subj_cls, subj_gt_cls)
                            and _class_eq(obj_cls, obj_gt_cls)
                        )
                    
                    triplet = {
                        'image_id': img_id,
                        'subject_id': subj_id,
                        'object_id': obj_id,
                        'subject_class': subj_cls,  # 预测的类别
                        'object_class': obj_cls,
                        'predicate': predicate,
                        'gt_subject_class': subj_gt_cls,
                        'gt_object_class': obj_gt_cls,
                        'subject_score': subj_score,
                        'object_score': obj_score,
                        'rel_score': rel_score,
                        'triple_score': triple_score,
                        'is_correct': is_correct,
                        'has_gt_edge': has_gt_edge,
                        'has_gt': rel_pred.get('has_gt', False),
                        'gt_predicate': rel_pred.get('gt_predicate'),
                    }
                    
                    per_image_triplets[img_id].append(triplet)
                    total_candidates += 1
    
    avg_per_image = total_candidates / len(per_image_triplets) if per_image_triplets else 0
    avg_per_pair = total_candidates / len(pair_predictions) if pair_predictions else 0
    
    print(f"   ✓ 生成 {total_candidates} 个三元组候选")
    if total_candidates == 0 and pair_predictions:
        print(
            f"   ⚠ 未生成任何候选：{missing_obj}/{len(pair_predictions)} 个 pair 因物体分类键不匹配而跳过。"
            " 请确认物体 JSON 的 obj_id 为 ``image_id_localId``，且与 GT/关系同一测试集。"
        )
    elif missing_obj:
        print(f"   ⚠ 有 {missing_obj} 个 pair 缺少物体分类条目（已跳过）")
    print(f"   ✓ 平均每图: {avg_per_image:.0f} 个")
    print(f"   ✓ 平均每 pair: {avg_per_pair:.0f} 个")
    per_pair_cand = obj_topk * obj_topk * max(1, 1)  # 谓词已 Top-1
    print(f"   ✓ 组合规模: 每 pair 最多 {obj_topk}×{obj_topk}×1 = {per_pair_cand} 个三元组（谓词 Top-1）")
    
    return dict(per_image_triplets)


# ==================== 评估指标计算 ====================

def compute_recall_at_ks(
    per_image_triplets: Dict[str, List[Dict]],
    gt_relations: Dict[str, List[Dict]],
    ks: List[int],
) -> Dict[str, Any]:
    """
    Recall@K：All / Base / Novel（按 **GT 谓词** 划分 base-novel）。
    - micro overall_recall：sum(命中) / sum(GT 条数)
    - macro avg_recall：每图 recall 的算术平均（与 evaluate_stage3_ovsgg 一致）
    """
    all_img_ids = sorted(
        set(per_image_triplets.keys()) | set(gt_relations.keys()),
        key=lambda x: (str(type(x)), str(x)),
    )
    results_by_k: Dict[str, Dict[str, Any]] = {}

    for k in ks:
        totals = {"all": [0, 0], "base": [0, 0], "novel": [0, 0]}
        macro_sum = {"all": 0.0, "base": 0.0, "novel": 0.0}
        macro_n = {"all": 0, "base": 0, "novel": 0}
        per_image_results: List[Dict[str, Any]] = []

        def _safe_r(num: int, den: int) -> float:
            return num / den if den else 0.0

        for img_id in all_img_ids:
            gt_rels = gt_relations.get(img_id, [])
            triplets = per_image_triplets.get(img_id, [])

            gt_set: Set[Tuple[str, str, str]] = set()
            gt_base: Set[Tuple[str, str, str]] = set()
            gt_novel: Set[Tuple[str, str, str]] = set()
            for rel in gt_rels:
                s = str(rel.get("subject_id", ""))
                o = str(rel.get("object_id", ""))
                p = rel.get("predicate", "")
                t = (s, o, p)
                gt_set.add(t)
                if _predicate_split_label(p) == "base":
                    gt_base.add(t)
                else:
                    gt_novel.add(t)

            if not gt_set:
                continue

            sorted_triplets = sorted(triplets, key=lambda x: x["triple_score"], reverse=True)
            topk = sorted_triplets[: min(k, len(sorted_triplets))]

            recalled_all: Set[Tuple[str, str, str]] = set()
            recalled_base: Set[Tuple[str, str, str]] = set()
            recalled_novel: Set[Tuple[str, str, str]] = set()
            for tri in topk:
                if not tri.get("is_correct"):
                    continue
                key = (tri["subject_id"], tri["object_id"], tri["predicate"])
                if key in gt_set:
                    recalled_all.add(key)
                if key in gt_base:
                    recalled_base.add(key)
                if key in gt_novel:
                    recalled_novel.add(key)

            r_all = _safe_r(len(recalled_all), len(gt_set))
            r_b = _safe_r(len(recalled_base), len(gt_base))
            r_n = _safe_r(len(recalled_novel), len(gt_novel))

            per_image_results.append(
                {
                    "image_id": img_id,
                    "k": k,
                    "actual_k": len(topk),
                    "recall@k": r_all,
                    "recall@k_base": r_b,
                    "recall@k_novel": r_n,
                    "recalled": len(recalled_all),
                    "total_gt": len(gt_set),
                    "recalled_base": len(recalled_base),
                    "total_gt_base": len(gt_base),
                    "recalled_novel": len(recalled_novel),
                    "total_gt_novel": len(gt_novel),
                }
            )

            totals["all"][0] += len(recalled_all)
            totals["all"][1] += len(gt_set)
            totals["base"][0] += len(recalled_base)
            totals["base"][1] += len(gt_base)
            totals["novel"][0] += len(recalled_novel)
            totals["novel"][1] += len(gt_novel)

            macro_sum["all"] += r_all
            macro_n["all"] += 1
            if gt_base:
                macro_sum["base"] += r_b
                macro_n["base"] += 1
            if gt_novel:
                macro_sum["novel"] += r_n
                macro_n["novel"] += 1

        def _overall(tag: str) -> float:
            a, b = totals[tag]
            return a / b if b else 0.0

        results_by_k[str(k)] = {
            "k": k,
            "avg_recall@k": macro_sum["all"] / macro_n["all"] if macro_n["all"] else 0.0,
            "overall_recall@k": _overall("all"),
            "avg_recall@k_base": macro_sum["base"] / macro_n["base"] if macro_n["base"] else 0.0,
            "overall_recall@k_base": _overall("base"),
            "avg_recall@k_novel": macro_sum["novel"] / macro_n["novel"] if macro_n["novel"] else 0.0,
            "overall_recall@k_novel": _overall("novel"),
            "total_images_evaluated": macro_n["all"],
            "total_recalled": totals["all"][0],
            "total_gt": totals["all"][1],
            "total_recalled_base": totals["base"][0],
            "total_gt_base": totals["base"][1],
            "total_recalled_novel": totals["novel"][0],
            "total_gt_novel": totals["novel"][1],
            "per_image_results": per_image_results,
        }

        blk = results_by_k[str(k)]
        print(f"\n📊 Recall@{k}  (All / Base / Novel，GT 谓词划分)")
        print(
            f"   micro R@{k}: all={blk['overall_recall@k']:.4f}  base={blk['overall_recall@k_base']:.4f}  novel={blk['overall_recall@k_novel']:.4f}"
        )
        print(
            f"   macro avg R@{k}: all={blk['avg_recall@k']:.4f}  base={blk['avg_recall@k_base']:.4f}  novel={blk['avg_recall@k_novel']:.4f}"
        )
        print(
            f"   计数: recalled {blk['total_recalled']}/{blk['total_gt']} | base {blk['total_recalled_base']}/{blk['total_gt_base']} | novel {blk['total_recalled_novel']}/{blk['total_gt_novel']}"
        )

    return {"results_by_k": results_by_k, "ks": ks}


def compute_mean_recall_at_ks(
    per_image_triplets: Dict[str, List[Dict]],
    gt_relations: Dict[str, List[Dict]],
    ks: List[int],
) -> Dict[str, Any]:
    """
    Mean Recall@K：对 50 个谓词各算「含该 GT 的图上的 recall」再对图平均，再对谓词取平均；
    mR_all / mR_base / mR_novel 与 evaluate_stage3_ovsgg 定义一致。
    """
    # image -> predicate -> set of GT triples
    gt_pred_by_image: Dict[str, Dict[str, Set[Tuple[str, str, str]]]] = {}
    for iid, gt_rels in gt_relations.items():
        m: Dict[str, Set[Tuple[str, str, str]]] = defaultdict(set)
        for rel in gt_rels:
            s = str(rel.get("subject_id", ""))
            o = str(rel.get("object_id", ""))
            p = rel.get("predicate", "")
            m[p].add((s, o, p))
        gt_pred_by_image[iid] = dict(m)

    results_by_k: Dict[str, Dict[str, Any]] = {}

    for k in ks:
        predicate_recall_lists: Dict[str, List[float]] = {p: [] for p in ALL_PREDICATE_NAMES}
        predicate_hit_total: Dict[str, Dict[str, int]] = {
            p: {"hit": 0, "total": 0} for p in ALL_PREDICATE_NAMES
        }

        for image_id, pred_map in gt_pred_by_image.items():
            triplets = per_image_triplets.get(image_id, [])
            sorted_triplets = sorted(triplets, key=lambda x: x["triple_score"], reverse=True)
            topk = sorted_triplets[: min(k, len(sorted_triplets))]
            topk_keys: Set[Tuple[str, str, str]] = set()
            for t in topk:
                if not t.get("is_correct"):
                    continue
                topk_keys.add((t["subject_id"], t["object_id"], t["predicate"]))

            for predicate, gt_triples in pred_map.items():
                if predicate not in predicate_recall_lists:
                    continue
                n_gt = len(gt_triples)
                if n_gt <= 0:
                    continue
                hit = sum(1 for trip in gt_triples if trip in topk_keys)
                predicate_recall_lists[predicate].append(hit / n_gt)
                predicate_hit_total[predicate]["hit"] += hit
                predicate_hit_total[predicate]["total"] += n_gt

        per_predicate: Dict[str, Any] = {}
        recalls_all: List[float] = []
        recalls_base: List[float] = []
        recalls_novel: List[float] = []

        for p in ALL_PREDICATE_NAMES:
            lst = predicate_recall_lists[p]
            avg_p = sum(lst) / len(lst) if lst else 0.0
            ht = predicate_hit_total[p]
            micro_r = (ht["hit"] / ht["total"]) if ht["total"] else 0.0
            cat = PREDICATE_CATEGORY_MAPPING.get(p, "base")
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

        mean_r = sum(recalls_all) / NUM_PREDICATES
        mean_r_base = sum(recalls_base) / NUM_BASE_PREDICATES if NUM_BASE_PREDICATES else 0.0
        mean_r_novel = sum(recalls_novel) / NUM_NOVEL_PREDICATES if NUM_NOVEL_PREDICATES else 0.0

        results_by_k[str(k)] = {
            "k": k,
            "mean_recall@k": mean_r,
            "mean_recall@k_base": mean_r_base,
            "mean_recall@k_novel": mean_r_novel,
            "total_predicates": NUM_PREDICATES,
            "num_base_predicates": NUM_BASE_PREDICATES,
            "num_novel_predicates": NUM_NOVEL_PREDICATES,
            "per_predicate_recall": per_predicate,
        }

        blk = results_by_k[str(k)]
        print(f"\n📊 Mean Recall@{k}  (All / Base / Novel)")
        print(
            f"   mR@{k}: all={blk['mean_recall@k']:.4f}  base={blk['mean_recall@k_base']:.4f}  novel={blk['mean_recall@k_novel']:.4f}"
        )

    return {"results_by_k": results_by_k, "ks": ks}


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(
        description='SGCLS 场景图评估器 - 解决组合爆炸问题'
    )
    parser.add_argument(
        '--obj_file',
        type=str,
        default=DEFAULT_OBJ_FILE,
        help=f'物体分类结果文件路径（predict_object_class_recall.py 的输出，默认: {DEFAULT_OBJ_FILE}）',
    )
    parser.add_argument(
        '--rel_file',
        type=str,
        default=DEFAULT_REL_FILE,
        help=f'关系预测结果文件路径（Stage1/Stage3，含 per_image_candidates 或 per_image_all_candidates，默认: {DEFAULT_REL_FILE}）',
    )
    parser.add_argument(
        '--input_file',
        type=str,
        default=DEFAULT_INPUT_FILE,
        help=f'原始输入文件路径（VG150 测试 GT，默认: {DEFAULT_INPUT_FILE}）',
    )
    parser.add_argument(
        '--output_file',
        type=str,
        default=DEFAULT_OUTPUT_FILE,
        help=f'输出结果文件路径（默认: {DEFAULT_OUTPUT_FILE}）',
    )
    parser.add_argument(
        '--obj_topk',
        type=int,
        default=1,
        help='每个物体保留的 Top-K 类别数（默认: 1，与 Top-1 物体 × Top-1 谓词评测一致）'
    )
    parser.add_argument(
        '--topk',
        type=int,
        default=None,
        help='仅计算单个 K 时指定（会覆盖 --ks）；不设则使用 --ks 默认 50 100',
    )
    parser.add_argument(
        '--ks',
        type=int,
        nargs='+',
        default=[50, 100],
        help='Recall@K 与 Mean Recall@K 的 K 列表（默认: 50 100）',
    )
    parser.add_argument(
        '--strict_mode',
        action='store_true',
        default=True,
        help='保留参数：Recall 打印用；三元组是否命中以 SGCLS 严格/宽松由 --relaxed_triplet 决定',
    )
    parser.add_argument(
        '--relaxed_triplet',
        action='store_true',
        default=False,
        help='仅当 GT 上存在该 (subj,obj,谓词) 即算命中，不要求主/客体预测类名与 GT 一致（非标准 SGCLS，便于对比）',
    )

    args = parser.parse_args()
    ks_list = [args.topk] if args.topk is not None else list(args.ks)

    print("=" * 80)
    print("SGCLS 场景图评估器")
    print("=" * 80)
    print(f"\n配置:")
    print(f"  物体分类结果: {args.obj_file}")
    print(f"  关系预测结果: {args.rel_file}")
    print(f"  原始输入文件: {args.input_file}")
    print(f"  物体 Top-K: {args.obj_topk}")
    print(f"  K 列表 (R@K / mR@K): {ks_list}")
    print(f"  SGCLS 三元组: {'宽松(边+谓词)' if args.relaxed_triplet else '严格(主类+谓词+客类)'}")
    print(f"  输出文件: {args.output_file}")
    print("=" * 80)
    
    # 1. 加载数据
    print("\n" + "=" * 80)
    print("1. 加载数据")
    print("=" * 80)
    
    obj_predictions = load_object_predictions(args.obj_file, topk=args.obj_topk)
    pair_predictions = load_relation_predictions(args.rel_file)
    gt_relations, gt_obj_class = load_gt_data(args.input_file)
    
    # 2. 计算三元组分数（解决组合爆炸）
    print("\n" + "=" * 80)
    print("2. 计算三元组分数")
    print("=" * 80)
    
    per_image_triplets = compute_triplet_scores_topk(
        pair_predictions,
        obj_predictions,
        gt_relations,
        gt_obj_class,
        obj_topk=args.obj_topk,
        relaxed_triplet=args.relaxed_triplet,
    )
    
    # 3. 计算 Recall@K
    print("\n" + "=" * 80)
    print("3. 计算评估指标")
    print("=" * 80)
    
    recall_pack = compute_recall_at_ks(per_image_triplets, gt_relations, ks_list)
    mean_recall_pack = compute_mean_recall_at_ks(per_image_triplets, gt_relations, ks_list)
    
    # 5. 保存结果
    print("\n" + "=" * 80)
    print("4. 保存结果")
    print("=" * 80)
    
    output_data = {
        'config': {
            'obj_file': args.obj_file,
            'rel_file': args.rel_file,
            'input_file': args.input_file,
            'obj_topk': args.obj_topk,
            'ks': ks_list,
            'topk_single': args.topk,
            'strict_mode': args.strict_mode,
            'relaxed_triplet': args.relaxed_triplet,
            'predicate_split': 'VG150 PREDICATE_CATEGORY_MAPPING (50 predicates, base/novel)',
            'sgcls_triple_definition': (
                'relaxed: gt edge + predicate only'
                if args.relaxed_triplet
                else 'strict: pred (subj_cls, pred, obj_cls) == gt classes + gt relation'
            ),
        },
        'summary': {
            'ks': ks_list,
            'obj_topk': args.obj_topk,
            'relation_top1_per_pair': True,
            # 不含 per_image_results / per_predicate_recall，避免 JSON 过大；完整见 recall_results / mean_recall_results
            'recall_by_k': {
                k: {kk: vv for kk, vv in recall_pack['results_by_k'][k].items() if kk != 'per_image_results'}
                for k in recall_pack['results_by_k']
            },
            'mean_recall_by_k': {
                k: {kk: vv for kk, vv in mean_recall_pack['results_by_k'][k].items() if kk != 'per_predicate_recall'}
                for k in mean_recall_pack['results_by_k']
            },
        },
        'recall_results': recall_pack,
        'mean_recall_results': mean_recall_pack,
    }
    
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)) or '.', exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 结果已保存到: {args.output_file}")
    
    # 6. 最终总结
    print("\n" + "=" * 80)
    print("最终评估结果（micro 为主：overall_* / mean_recall@k）")
    print("=" * 80)
    for k in ks_list:
        rk = str(k)
        rblk = recall_pack["results_by_k"][rk]
        mblk = mean_recall_pack["results_by_k"][rk]
        print(f"\n--- K = {k} ---")
        print(
            f"R@{k} (micro):  all={rblk['overall_recall@k']:.4f}  base={rblk['overall_recall@k_base']:.4f}  novel={rblk['overall_recall@k_novel']:.4f}"
        )
        print(
            f"mR@{k}: all={mblk['mean_recall@k']:.4f}  base={mblk['mean_recall@k_base']:.4f}  novel={mblk['mean_recall@k_novel']:.4f}"
        )
    print("=" * 80)
    print("\n✅ 评估完成!")


if __name__ == '__main__':
    main()
