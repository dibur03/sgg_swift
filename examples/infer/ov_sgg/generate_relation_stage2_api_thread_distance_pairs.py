"""
第二阶段（变体）：仅使用「距离过滤」后的物体对进行 CoT 生成，不依赖一阶段 embedding / no-relation 过滤后的 pair 列表。

- Pair 来源：与 predict_scene_graph_recall_stage1.py 一致，从 filtered_pairs JSON
  (`filtered_results[image_id].filtered_pairs` = [[subject_id, object_id], ...]) 读取。
- 谓词提示：默认使用 VG150 固定列表前 K 个（无 stage1 相似度排序）；与
  generate_relation_stage2_api_thread.py 的 `--all_combinations` 行为一致。

用法示例：
  python generate_relation_stage2_api_thread_distance_pairs.py \\
    --input_data /path/to/test_2000_images.json \\
    --filtered_pairs_file /path/to/filtered_pairs_2000_01.json \\
    --output /path/to/stage2_distance_only.json

  # 与一阶段 --disable_distance_filter 对齐：不做距离过滤，用全 N*(N-1) pair
  python generate_relation_stage2_api_thread_distance_pairs.py \\
    --input_data ... --output ... --disable_distance_filter
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

# 复用原 stage2 的 API、线程池与单条推理逻辑
import generate_relation_stage2_api_thread as s2

# 默认与 predict_scene_graph_recall_stage1.py 对齐
DEFAULT_INPUT_DATA = (
    "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json"
)
DEFAULT_FILTERED_PAIRS_FILE = (
    "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/filtered_pairs_2000_01.json"
)
DEFAULT_OUTPUT = (
    "/public/home/xiaojw2025/Data/stage2/stage2_cot_distance_pairs_only.json"
)


def resolve_filtered_key(image_id, filtered_pairs_dict: dict):
    """与 predict_scene_graph_recall_stage1.py 中 worker 内 _resolve_filtered_key 一致。"""
    if image_id in filtered_pairs_dict:
        return filtered_pairs_dict[image_id]
    sk = str(image_id)
    if sk in filtered_pairs_dict:
        return filtered_pairs_dict[sk]
    if isinstance(image_id, str) and image_id.isdigit():
        ik = int(image_id)
        if ik in filtered_pairs_dict:
            return filtered_pairs_dict[ik]
    return None


def load_filtered_pairs_dict(path: str) -> dict | None:
    """加载 filtered_pairs JSON，返回 filtered_results 映射。"""
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "filtered_results" in data:
        return data["filtered_results"]
    # 兼容直接以 image_id 为顶层的格式
    if data and isinstance(next(iter(data.values())), dict) and "filtered_pairs" in next(
        iter(data.values())
    ):
        return data
    return None


def prepare_data_distance_filtered_pairs(
    input_data: list,
    filtered_pairs_dict: dict | None,
    ranked_predicates_top: int = 10,
    verbose: bool = True,
) -> list:
    """
    对每张图，仅保留距离过滤后的物体对；ranked_predicates 使用默认 VG150 列表前 K 项
    （与 all_combinations 模式一致，无 stage1 相似度排序）。
    """
    _t0 = time.time()
    default_predicates = s2.DEFAULT_PREDICATES[:ranked_predicates_top]
    all_pairs: list = []
    n_images = len(input_data)
    missing_filter_count = 0
    skipped_invalid = 0

    for img_idx, img_data in enumerate(input_data):
        if verbose and n_images > 50 and (img_idx + 1) % 200 == 0:
            print(
                f"    [距离过滤 pair] 已处理 {img_idx + 1}/{n_images} 张图，"
                f"当前 pair 数 {len(all_pairs)}，耗时 {time.time() - _t0:.1f}s"
            )

        image_id = img_data["image_id"]
        image_path = img_data["image_path"]
        objects = img_data.get("objects", [])
        relations = img_data.get("relations", [])

        if len(objects) < 2:
            continue

        gt_relations_map = {}
        for rel in relations:
            sid, oid, pred = rel.get("subject_id"), rel.get("object_id"), rel.get("predicate")
            if sid is not None and oid is not None and pred:
                key = (sid, oid)
                if key not in gt_relations_map:
                    gt_relations_map[key] = []
                gt_relations_map[key].append(pred)

        obj_dict = {obj["id"]: obj for obj in objects}

        fp_data = (
            resolve_filtered_key(image_id, filtered_pairs_dict)
            if filtered_pairs_dict is not None
            else None
        )

        if fp_data is None:
            missing_filter_count += 1
            if verbose and missing_filter_count <= 3:
                print(
                    f"    ⚠️  image_id={image_id} 无距离过滤条目，跳过该图（请检查 filtered_pairs 是否覆盖）"
                )
            continue

        filtered_pairs_list = fp_data.get("filtered_pairs", [])
        if not filtered_pairs_list:
            continue

        for pair in filtered_pairs_list:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                skipped_invalid += 1
                continue
            subject_id, object_id = pair[0], pair[1]
            if subject_id == object_id:
                continue
            if subject_id not in obj_dict or object_id not in obj_dict:
                skipped_invalid += 1
                continue

            subj_obj = obj_dict[subject_id]
            obj_obj = obj_dict[object_id]
            subject_name = subj_obj["class_name"]
            object_name = obj_obj["class_name"]

            gt_predicates = gt_relations_map.get((subject_id, object_id), [])
            has_gt = len(gt_predicates) > 0

            all_pairs.append(
                {
                    "image_id": image_id,
                    "image_path": image_path,
                    "subject_id": subject_id,
                    "object_id": object_id,
                    "subject": subject_name,
                    "object": object_name,
                    "subject_obj": subj_obj,
                    "object_obj": obj_obj,
                    "ranked_predicates": list(default_predicates),
                    "has_gt": has_gt,
                    "gt_predicates": gt_predicates,
                }
            )

    if verbose:
        print(
            f"    [距离过滤 pair] 全部完成，共 {len(all_pairs)} 个配对，"
            f"无过滤条目的图 {missing_filter_count} 张，无效/缺物体 skip {skipped_invalid}，"
            f"总耗时 {time.time() - _t0:.1f}s"
        )
    return all_pairs


def main():
    parser = argparse.ArgumentParser(
        description="Stage2 CoT：仅距离过滤后的 pair（不依赖 stage1 过滤结果）"
    )
    parser.add_argument("--input_data", type=str, default=DEFAULT_INPUT_DATA)
    parser.add_argument(
        "--filtered_pairs_file",
        type=str,
        default=DEFAULT_FILTERED_PAIRS_FILE,
        help="与 stage1 相同的距离过滤 JSON（含 filtered_results）",
    )
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--api_base_url", type=str, default=None)
    parser.add_argument("--api_key", type=str, default=s2.API_KEY)
    parser.add_argument("--api_model", type=str, default=s2.API_MODEL_NAME)
    parser.add_argument("--max_workers", type=int, default=108)
    parser.add_argument("--max_tokens", type=int, default=s2.MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=s2.TEMPERATURE)
    parser.add_argument("--timeout", type=int, default=s2.API_TIMEOUT)
    parser.add_argument("--max_retries", type=int, default=s2.API_MAX_RETRIES)
    parser.add_argument("--top_k", type=int, default=s2.TOP_K_RELATIONS)
    parser.add_argument(
        "--ranked_predicates_top",
        type=int,
        default=10,
        help="默认谓词列表取前 K 个写入 ranked_predicates（与 all_combinations 一致）",
    )
    parser.add_argument(
        "--disable_distance_filter",
        action="store_true",
        help="不做距离过滤，等价于每张图全 N*(N-1) pair（与 stage1 --disable_distance_filter 对齐）",
    )
    args = parser.parse_args()

    s2.TOP_K_RELATIONS = args.top_k
    s2.MAX_NEW_TOKENS = args.max_tokens
    s2.TEMPERATURE = args.temperature
    s2.API_TIMEOUT = args.timeout
    s2.API_MAX_RETRIES = args.max_retries

    api_key = args.api_key or os.getenv("OPENAI_API_KEY", "dummy-key")

    if args.api_base_url and args.api_base_url != s2.API_BASE_URL:
        url_match = re.match(r"http://([^:]+):(\d+)/v1", args.api_base_url)
        if url_match:
            api_host = url_match.group(1)
            api_ports = [int(url_match.group(2))]
        else:
            api_host = s2.API_HOST
            api_ports = s2.API_PORTS
    else:
        api_host = s2.API_HOST
        api_ports = s2.API_PORTS

    print("=" * 80)
    print("Stage2（距离过滤 pair 专用）：不依赖 stage1 过滤后的 pair 列表")
    print("=" * 80)
    print(f"✓ 输入数据: {args.input_data}")
    print(f"✓ 输出: {args.output}")
    if args.disable_distance_filter:
        print("✓ Pair 来源: 全 N*(N-1)（--disable_distance_filter）")
    else:
        print(f"✓ Pair 来源: 距离过滤文件 → {args.filtered_pairs_file}")
    print(f"✓ ranked_predicates: DEFAULT 前 {args.ranked_predicates_top} 个谓词")
    print(f"✓ API: {api_host} ports={api_ports} model={args.api_model}")

    print("\n📖 加载 input_data ...")
    with open(args.input_data, "r", encoding="utf-8") as f:
        input_data = json.load(f)

    if args.disable_distance_filter:
        print("📖 准备 pair（全组合，与 stage2 --all_combinations 一致）...")
        all_pairs = s2.prepare_data_from_raw_all_combinations(
            input_data,
            default_predicates=s2.DEFAULT_PREDICATES,
            verbose=True,
        )
        # 与 --ranked_predicates_top 对齐（原函数写死前 10，这里覆盖）
        if args.ranked_predicates_top != 10:
            rp = s2.DEFAULT_PREDICATES[: args.ranked_predicates_top]
            for p in all_pairs:
                p["ranked_predicates"] = list(rp)
    else:
        print("📖 加载距离过滤结果 ...")
        filtered_pairs_dict = load_filtered_pairs_dict(args.filtered_pairs_file)
        if not filtered_pairs_dict:
            print(
                f"❌ 无法加载 filtered_pairs: {args.filtered_pairs_file}\n"
                "   请检查路径，或使用 --disable_distance_filter",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"   已加载 {len(filtered_pairs_dict)} 张图的 filtered 条目")
        all_pairs = prepare_data_distance_filtered_pairs(
            input_data,
            filtered_pairs_dict,
            ranked_predicates_top=args.ranked_predicates_top,
            verbose=True,
        )

    print(f"   共 {len(all_pairs)} 个配对需要处理")

    final_existing = s2.load_existing_results(args.output)
    if final_existing:
        done = s2.get_processed_pairs(final_existing)
        print(f"✓ 已有结果中的配对: {len(done)}")
        remain = []
        for p in all_pairs:
            sid, oid = p.get("subject_id"), p.get("object_id")
            if sid is not None and oid is not None:
                key = (p["image_id"], sid, oid)
            else:
                key = (p["image_id"], p["subject"], p["object"])
            if key not in done:
                remain.append(p)
        all_pairs = remain
        print(f"✓ 待处理: {len(all_pairs)}")
        if not all_pairs:
            print("✓ 全部已完成")
            return

    print("\n[执行] ThreadPool 推理 ...")
    # 在最终 JSON 的 summary 中写入来源说明（通过临时覆写最后一次保存前的 summary 做不到，
    # 因此在推理后追加写 summary 字段需改 s2；这里仅打印说明，用户可从脚本名与参数辨认。）
    s2.inference_with_thread_pool(
        all_pairs,
        api_host,
        api_ports,
        api_key,
        args.api_model,
        args.output,
        max_workers=args.max_workers,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )

    # 追加 meta 到输出文件
    try:
        with open(args.output, "r", encoding="utf-8") as f:
            out = json.load(f)
        if "summary" not in out:
            out["summary"] = {}
        out["summary"]["pair_source"] = (
            "all_nxn" if args.disable_distance_filter else "distance_filtered_only"
        )
        out["summary"]["filtered_pairs_file"] = (
            None if args.disable_distance_filter else args.filtered_pairs_file
        )
        out["summary"]["ranked_predicates_top"] = args.ranked_predicates_top
        out["summary"]["note"] = (
            "不依赖 stage1 embedding/no-relation 过滤；pair 仅由距离过滤 JSON 或全组合决定。"
        )
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"✓ 已在 summary 中写入 pair_source 与 note")
    except Exception as e:
        print(f"⚠️  写入 meta 失败（可忽略）: {e}")

    print(f"\n✓ 完成: {args.output}")


if __name__ == "__main__":
    main()
