"""
PredCls 全流程 Pair 过滤分析脚本

分析从原始全配对到最终评估，每一步过滤掉了多少 pair，其中多少含 GT 关系。

步骤:
  Step 0: 初始全配对 N×(N-1)
  Step 1: 距离过滤 (filter_object_pairs_batch.py)
  Step 2: Stage1 no-relation 过滤 + per-image top-K pair 选择 (predict_scene_graph_recall_stage1.py)
  Step 3: Stage2 top100 候选选取 (generate_relation_stage2_api_thread.py)

参考: sgcls/analyze_filter_pipeline.py
"""

import json
import argparse
import os
from collections import defaultdict

# ==================== 默认路径 (PredCls 设置) ====================
DATASET_DIR = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150"
OUTPUT_BASE_DIR = "/public/home/xiaojw2025/Data/embedding_similarity/qwen3vl_embedding"

DEFAULT_GT_FILE = f"{DATASET_DIR}/test_2000_images.json"
DEFAULT_DISTANCE_FILTER_FILE = f"{DATASET_DIR}/filtered_pairs_2000_01.json"
DEFAULT_STAGE1_FILE = f"{OUTPUT_BASE_DIR}/result_recall_2000_filter_01_norelation_filter_15c.json"


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def analyze_pipeline(gt_file, distance_filter_file, stage1_file, skip_distance_filter=False):
    # ==================== 加载数据 ====================
    print("=" * 90)
    print("PredCls 全流程 Pair 过滤分析")
    print("=" * 90)

    print(f"\n📖 加载 GT 数据: {gt_file}")
    gt_data = load_json(gt_file)

    dist_data = None
    if distance_filter_file and os.path.exists(distance_filter_file) and not skip_distance_filter:
        print(f"📖 加载距离过滤结果: {distance_filter_file}")
        dist_data = load_json(distance_filter_file)
    else:
        if skip_distance_filter:
            print(f"⚠️  跳过距离过滤 (--skip_distance_filter)，Step 1 = Step 0")
        else:
            print(f"⚠️  距离过滤文件不存在或未指定，Step 1 = Step 0: {distance_filter_file}")

    stage1_data = None
    if stage1_file and os.path.exists(stage1_file):
        print(f"📖 加载 Stage1 结果: {stage1_file}")
        stage1_data = load_json(stage1_file)
    else:
        print(f"⚠️  Stage1 结果文件不存在，跳过 Step 2/3 分析: {stage1_file}")

    # ==================== Step 0: 初始全配对 ====================
    gt_pairs_per_image = {}  # img_id -> set of (subj_id, obj_id, predicate)
    gt_pair_pairs_per_image = {}  # img_id -> set of (subj_id, obj_id) -- 不区分谓词的 pair
    initial_pairs_per_image = {}  # img_id -> total N*(N-1)
    total_initial_pairs = 0
    total_gt_triples = 0
    total_gt_pairs = 0  # unique (subj, obj) pairs with GT

    for img in gt_data:
        img_id = str(img['image_id'])
        n_obj = len(img.get('objects', []))
        n_pairs = n_obj * (n_obj - 1) if n_obj > 1 else 0
        initial_pairs_per_image[img_id] = n_pairs
        total_initial_pairs += n_pairs

        gt_triples = set()
        gt_pair_set = set()
        for rel in img.get('relations', []):
            gt_triples.add((rel['subject_id'], rel['object_id'], rel['predicate']))
            gt_pair_set.add((rel['subject_id'], rel['object_id']))
        gt_pairs_per_image[img_id] = gt_triples
        gt_pair_pairs_per_image[img_id] = gt_pair_set
        total_gt_triples += len(gt_triples)
        total_gt_pairs += len(gt_pair_set)

    # ==================== Step 1: 距离过滤 ====================
    dist_pairs_per_image = {}  # img_id -> set of (subj_id, obj_id)，用于 Step 2 交集校验

    if dist_data:
        dist_summary = dist_data.get('summary', {})
        dist_results = dist_data.get('filtered_results', {})

        dist_kept_pairs = 0
        dist_kept_gt_triples = 0
        dist_kept_gt_pairs = 0

        for img_id_raw, result in dist_results.items():
            img_id = str(img_id_raw)
            filtered_pairs = result.get('filtered_pairs', [])
            pair_set = set()
            for p in filtered_pairs:
                pair_set.add((p[0], p[1]))
            dist_pairs_per_image[img_id] = pair_set
            dist_kept_pairs += len(pair_set)

            gt_triples = gt_pairs_per_image.get(img_id, set())
            gt_pair_set = gt_pair_pairs_per_image.get(img_id, set())
            kept_gt_triples = set()
            kept_gt_pair = set()
            for subj, obj, pred in gt_triples:
                if (subj, obj) in pair_set:
                    kept_gt_triples.add((subj, obj, pred))
                    kept_gt_pair.add((subj, obj))
            dist_kept_gt_triples += len(kept_gt_triples)
            dist_kept_gt_pairs += len(kept_gt_pair)
    else:
        # 无距离过滤：Step 1 = Step 0，构建每图全量 pair 集合
        dist_kept_pairs = total_initial_pairs
        dist_kept_gt_triples = total_gt_triples
        dist_kept_gt_pairs = total_gt_pairs
        for img in gt_data:
            img_id = str(img['image_id'])
            obj_ids = [o['id'] for o in img.get('objects', [])]
            pair_set = set()
            for i, s in enumerate(obj_ids):
                for j, o in enumerate(obj_ids):
                    if i != j:
                        pair_set.add((s, o))
            dist_pairs_per_image[img_id] = pair_set

    # ==================== Step 2 & 3: Stage1 过滤 + Stage2 top100 ====================
    stage1_kept_pairs = 0
    stage1_kept_gt_triples = 0
    stage1_kept_gt_pairs = 0
    stage2_kept_pairs = 0
    stage2_kept_gt_triples = 0
    stage2_kept_gt_pairs = 0

    nf_stats = {}
    tk_stats = {}

    stage1_candidates = {}
    if stage1_data:
        nf_stats = stage1_data.get('summary', {}).get('no_relation_filter_stats', {})
        tk_stats = stage1_data.get('summary', {}).get('topk_filter_stats', {})

        # PredCls Stage1 输出: per_image_all_candidates 或 per_image_candidates
        # per_image_all_candidates = Stage1 过滤后的全部候选
        # per_image_top100_candidates = 每图 top100 候选条目（用于 Stage2 默认）
        per_image_all = stage1_data.get('per_image_all_candidates', {})
        per_image_top100 = stage1_data.get('per_image_top100_candidates', {})
        per_image_candidates = stage1_data.get('per_image_candidates', {})

        # 优先使用 per_image_all_candidates，其次 per_image_candidates（SGCLS 兼容）
        stage1_candidates = per_image_all or per_image_candidates

        if not stage1_candidates:
            print("⚠️  Stage1 结果中无 per_image_all_candidates 或 per_image_candidates，跳过 Step 2/3")
        else:
            # 获取 Step 1 的 pair 集合（用于交集校验，确保 Step 2 <= Step 1）
            def get_step1_pairs(img_id):
                """解析 image_id，获取该图在 Step 1 的 pair 集合"""
                for k in (str(img_id), img_id, int(img_id) if isinstance(img_id, str) and img_id.isdigit() else None):
                    if k is not None and k in dist_pairs_per_image:
                        return dist_pairs_per_image[k]
                return set()

            for img_id_raw, candidates in stage1_candidates.items():
                img_id = str(img_id_raw)
                gt_triples = gt_pairs_per_image.get(img_id, gt_pairs_per_image.get(img_id_raw, set()))
                step1_pair_set = get_step1_pairs(img_id) or get_step1_pairs(img_id_raw)

                # Step 2: Stage1 剩余（no-relation + top-K 过滤后）
                # 关键：只统计同时属于 Step 1 的 pair，确保 Step 2 <= Step 1（与 SGCLS 一致）
                s1_pairs = set()
                s1_gt_triples = set()
                s1_gt_pairs = set()
                for c in candidates:
                    pk = (c.get('subject_id'), c.get('object_id'))
                    if pk in step1_pair_set:
                        s1_pairs.add(pk)
                        if c.get('has_gt') and c.get('gt_predicates'):
                            for pred in c['gt_predicates']:
                                triple = (c['subject_id'], c['object_id'], pred)
                                if triple in gt_triples:
                                    s1_gt_triples.add(triple)
                                    s1_gt_pairs.add(pk)
                stage1_kept_pairs += len(s1_pairs)
                stage1_kept_gt_triples += len(s1_gt_triples)
                stage1_kept_gt_pairs += len(s1_gt_pairs)

                # Step 3: Stage2 top100 候选选取
                # 与 Stage2 代码保持一致：优先从 per_image_all 重新派生 top100
                # 确保使用过滤后的数据（如果一阶段启用了 top-K 过滤）
                if per_image_all and img_id in per_image_all:
                    sorted_cands = sorted(per_image_all[img_id], key=lambda x: x.get('similarity', 0), reverse=True)
                    top100 = sorted_cands[:100]
                elif img_id in per_image_top100:
                    top100 = per_image_top100[img_id]
                else:
                    sorted_cands = sorted(candidates, key=lambda x: x.get('similarity', 0), reverse=True)
                    top100 = sorted_cands[:100]

                s2_pairs = set()
                s2_gt_triples = set()
                s2_gt_pairs = set()
                for c in top100:
                    pk = (c.get('subject_id'), c.get('object_id'))
                    if pk in step1_pair_set:
                        s2_pairs.add(pk)
                        if c.get('has_gt') and c.get('gt_predicates'):
                            for pred in c['gt_predicates']:
                                triple = (c['subject_id'], c['object_id'], pred)
                                if triple in gt_triples:
                                    s2_gt_triples.add(triple)
                                    s2_gt_pairs.add(pk)
                stage2_kept_pairs += len(s2_pairs)
                stage2_kept_gt_triples += len(s2_gt_triples)
                stage2_kept_gt_pairs += len(s2_gt_pairs)

    # ==================== 输出报告 ====================
    print("\n" + "=" * 90)
    print("                    PredCls 全流程 Pair 过滤分析报告")
    print("=" * 90)

    W = 90
    header = f"{'步骤':<30} {'Pair 数':>12} {'GT Triple':>12} {'GT Pair':>10} {'GT Triple%':>10}"
    print(f"\n{header}")
    print("-" * W)

    def row(label, pairs, gt_triples_cnt, gt_pairs_cnt):
        gt_pct = f"{gt_triples_cnt / total_gt_triples * 100:.1f}%" if total_gt_triples else "N/A"
        print(f"{label:<30} {pairs:>12,} {gt_triples_cnt:>12,} {gt_pairs_cnt:>10,} {gt_pct:>10}")

    row("Step 0: 初始全配对", total_initial_pairs, total_gt_triples, total_gt_pairs)
    row("Step 1: 距离过滤后", dist_kept_pairs, dist_kept_gt_triples, dist_kept_gt_pairs)

    if stage1_data and stage1_candidates:
        top_k = stage1_data.get('summary', {}).get('top_pairs_per_image', 0)
        step2_label = "Step 2: Stage1 过滤后"
        if top_k > 0:
            step2_label += f" (no-rel+top{top_k})"
        else:
            step2_label += " (no-rel)"
        row(step2_label, stage1_kept_pairs, stage1_kept_gt_triples, stage1_kept_gt_pairs)
        row("Step 3: Stage2 top100选取后", stage2_kept_pairs, stage2_kept_gt_triples, stage2_kept_gt_pairs)

    print("-" * W)

    # 逐步过滤量
    print(f"\n{'逐步过滤量':}")
    print("-" * W)

    def delta_row(label, prev_pairs, curr_pairs, prev_gt, curr_gt, prev_gtp, curr_gtp):
        dp = prev_pairs - curr_pairs
        dg = prev_gt - curr_gt
        dgp = prev_gtp - curr_gtp
        pct = f"{dp / prev_pairs * 100:.1f}%" if prev_pairs else "N/A"
        gt_loss_pct = f"{dg / total_gt_triples * 100:.2f}%" if total_gt_triples else "N/A"
        print(f"  {label:<28} 过滤 {dp:>10,} pair ({pct:>6})   丢失 GT triple: {dg:>6,} ({gt_loss_pct:>6})   丢失 GT pair: {dgp:>5,}")

    delta_row("Step 0→1 距离过滤",
              total_initial_pairs, dist_kept_pairs,
              total_gt_triples, dist_kept_gt_triples,
              total_gt_pairs, dist_kept_gt_pairs)

    if stage1_data and stage1_candidates:
        delta_row("Step 1→2 no-relation过滤",
                  dist_kept_pairs, stage1_kept_pairs,
                  dist_kept_gt_triples, stage1_kept_gt_triples,
                  dist_kept_gt_pairs, stage1_kept_gt_pairs)

        delta_row("Step 2→3 top100候选选取",
                  stage1_kept_pairs, stage2_kept_pairs,
                  stage1_kept_gt_triples, stage2_kept_gt_triples,
                  stage1_kept_gt_pairs, stage2_kept_gt_pairs)

    print("-" * W)

    # 附加：no-relation 过滤器内部统计
    if nf_stats:
        print(f"\n📊 Stage1 no-relation 过滤器统计:")
        print(f"   过滤 pair 数:           {nf_stats.get('pairs_filtered_total', 'N/A')}")
        print(f"   其中无 GT（正确过滤）:  {nf_stats.get('pairs_filtered_no_gt', 'N/A')}")
        print(f"   其中有 GT（误过滤）:    {nf_stats.get('pairs_filtered_with_gt', 'N/A')}")

    if tk_stats and tk_stats.get('topk_filtered_total', 0) > 0:
        print(f"\n📊 Stage1 Per-Image Top-K Pair Selection 统计:")
        print(f"   过滤 pair 数:           {tk_stats.get('topk_filtered_total', 0)}")
        print(f"   其中无 GT（正确过滤）:  {tk_stats.get('topk_filtered_no_gt', 0)}")
        print(f"   其中有 GT（误过滤）:    {tk_stats.get('topk_filtered_with_gt', 0)}")

    # 最终 GT 保留率
    print(f"\n{'=' * W}")
    print(f"GT Triple 保留率（相对初始 {total_gt_triples} 个 GT triple）:")
    print(f"  距离过滤后:          {dist_kept_gt_triples}/{total_gt_triples} = {dist_kept_gt_triples / total_gt_triples * 100:.2f}%")
    if stage1_data and stage1_candidates:
        print(f"  no-relation过滤后:   {stage1_kept_gt_triples}/{total_gt_triples} = {stage1_kept_gt_triples / total_gt_triples * 100:.2f}%")
        print(f"  top100选取后:        {stage2_kept_gt_triples}/{total_gt_triples} = {stage2_kept_gt_triples / total_gt_triples * 100:.2f}%")
    print(f"{'=' * W}")
    print(f"\n✅ 分析完成！")


def main():
    parser = argparse.ArgumentParser(
        description='PredCls 全流程 Pair 过滤分析',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python analyze_filter_pipeline.py
  python analyze_filter_pipeline.py --stage1_file /path/to/stage1_results.json
  python analyze_filter_pipeline.py --skip_distance_filter   # 无距离过滤时的分析
        """
    )
    parser.add_argument('--gt_file', type=str, default=DEFAULT_GT_FILE,
                        help=f'GT 数据文件 (默认: {DEFAULT_GT_FILE})')
    parser.add_argument('--distance_filter_file', type=str, default=DEFAULT_DISTANCE_FILTER_FILE,
                        help=f'距离过滤结果文件 (默认: {DEFAULT_DISTANCE_FILTER_FILE})')
    parser.add_argument('--stage1_file', type=str, default=DEFAULT_STAGE1_FILE,
                        help=f'Stage1 结果文件 (默认: {DEFAULT_STAGE1_FILE})')
    parser.add_argument('--skip_distance_filter', action='store_true',
                        help='跳过距离过滤，将 Step 1 视为与 Step 0 相同（用于无距离过滤的 Stage1 结果分析）')
    args = parser.parse_args()

    analyze_pipeline(
        args.gt_file,
        args.distance_filter_file,
        args.stage1_file,
        skip_distance_filter=args.skip_distance_filter
    )


if __name__ == '__main__':
    main()
