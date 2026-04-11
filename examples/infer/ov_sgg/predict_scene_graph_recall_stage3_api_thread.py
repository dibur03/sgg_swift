"""
Stage3（API 版）：通过已部署的 embedding 服务（推荐：swift deploy + vLLM 后端）做关系预测与 Recall 评测。

服务端：
  见同目录 vllm_setup_stage3_embedding.sh（与 vllm_setup.sh / generate_relation_stage2_api_thread.py 风格一致）。

客户端：
  - HTTP POST /v1/embeddings（与 ms-swift SwiftDeploy 一致；body: model, input, 可选 images 为 base64 列表）
  - 多端口轮询负载均衡（参考 generate_relation_stage2_api_thread.py）
  - 谓词探针向量：对服务发起多条文本 embedding，本地拼成 emb/mask 后与 predict_scene_graph_recall_stage3 相同方式算相似度

依赖：requests、torch、tqdm、openai 可不装（本脚本仅用 requests）。

用法示例：
  export API_HOST=127.0.0.1
  export API_PORTS=9081,9082,9083,9084
  python predict_scene_graph_recall_stage3_api_thread.py \\
    --api_model Qwen3-VL-Embedding-2B \\
    --stage2_file /path/to/stage2.json \\
    --input_file /path/to/test_images.json \\
    --output_file /path/to/stage3_api_out.json
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

import requests
import torch
from tqdm import tqdm

# 与同目录 Stage3 脚本共享数据与评测逻辑（会触发该模块顶部的注意力检测打印，可忽略）
script_dir = os.path.dirname(os.path.abspath(__file__))
ms_swift_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
if ms_swift_root not in sys.path:
    sys.path.insert(0, ms_swift_root)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

import predict_scene_graph_recall_stage3 as s3


try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore

# ========== 默认路径（与 predict_scene_graph_recall_stage3.py 对齐，可用参数覆盖） ==========
STAGE2_OUTPUT_FILE = s3.STAGE2_OUTPUT_FILE
INPUT_FILE = s3.INPUT_FILE
OUTPUT_FILE = s3.OUTPUT_FILE.replace(".json", "_api.json")

API_HOST = os.environ.get("API_HOST", "127.0.0.1")
API_PORTS_STR = os.environ.get("API_PORTS", "9081,9082,9083,9084")
API_KEY = os.environ.get("OPENAI_API_KEY", "dummy-key")
API_MODEL_NAME = os.environ.get("API_EMBEDDING_MODEL", "Qwen3-VL-Embedding-2B")

API_TIMEOUT = float(os.environ.get("API_TIMEOUT", "600"))
API_MAX_RETRIES = int(os.environ.get("API_MAX_RETRIES", "3"))
API_MAX_WORKERS = int(os.environ.get("API_MAX_WORKERS", "32"))


def _parse_ports(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


class EmbeddingServicePool:
    """线程安全轮询 + 每 base_url 一个 requests.Session。"""

    def __init__(self, host: str, ports: List[int], api_key: str):
        self.host = host
        self.ports = ports
        self.lock = Lock()
        self._idx = 0
        self.sessions: Dict[str, requests.Session] = {}
        for p in ports:
            base = f"http://{host}:{p}/v1"
            sess = requests.Session()
            sess.headers.update(
                {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                }
            )
            self.sessions[base] = sess

    def embed(
        self,
        model: str,
        text: str,
        *,
        image_paths: Optional[List[str]] = None,
    ) -> List[float]:
        last_err = None
        order = list(range(len(self.ports)))
        with self.lock:
            start = self._idx % len(order)
            self._idx += 1
        perm = order[start:] + order[:start]
        body: Dict[str, Any] = {"model": model, "input": text}
        if image_paths:
            imgs = []
            for pth in image_paths:
                with open(pth, "rb") as f:
                    imgs.append(base64.b64encode(f.read()).decode("ascii"))
            body["images"] = imgs

        for pi in perm:
            p = self.ports[pi]
            base = f"http://{self.host}:{p}/v1"
            sess = self.sessions[base]
            for attempt in range(API_MAX_RETRIES):
                try:
                    r = sess.post(
                        f"{base}/embeddings",
                        json=body,
                        timeout=API_TIMEOUT,
                    )
                    if r.status_code >= 400:
                        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
                    data = r.json()
                    if data.get("object") == "error" or (
                        "message" in data and "data" not in data
                    ):
                        raise RuntimeError(data.get("message", str(data)[:500]))
                    emb = data["data"][0]["embedding"]
                    return [float(x) for x in emb]
                except Exception as e:
                    last_err = e
                    time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"embedding 失败: {last_err}")


def precompute_predicate_vectors_api(
    pool: EmbeddingServicePool,
    model: str,
    predicates: List[str],
    templates_json_path: Optional[str],
    *,
    use_predicate_level_families: bool,
    max_workers: int,
) -> Dict[str, Any]:
    use_file = bool(templates_json_path) and os.path.isfile(templates_json_path or "")
    template_lists = s3.load_predicate_template_lists(
        templates_json_path if use_file else "",
        predicates,
        use_predicate_level_families=use_predicate_level_families,
    )
    texts: List[str] = []
    index_map: List[Tuple[int, int]] = []
    for pi, ts in enumerate(template_lists):
        for ti, t in enumerate(ts):
            texts.append(t)
            index_map.append((pi, ti))

    n = len(texts)
    out_vecs: List[Optional[List[float]]] = [None] * n

    def _job(i: int, txt: str) -> Tuple[int, List[float]]:
        return i, pool.embed(model, txt)

    workers = max(1, min(max_workers, n))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_job, i, texts[i]) for i in range(n)]
        for fut in tqdm(as_completed(futs), total=n, desc="谓词 embedding(API)"):
            i, vec = fut.result()
            out_vecs[i] = vec

    dim = len(out_vecs[0] or [])
    num_p = len(predicates)
    counts = [len(t) for t in template_lists]
    t_max = max(counts) if counts else 1
    emb = torch.zeros(num_p, t_max, dim, dtype=torch.float32)
    mask = torch.zeros(num_p, t_max, dtype=torch.float32)
    for vec, (pi, ti) in zip(out_vecs, index_map):
        assert vec is not None
        emb[pi, ti] = torch.tensor(vec, dtype=torch.float32)
        mask[pi, ti] = 1.0
    return {
        "mode": "multi_template" if (use_file or max(counts) > 1) else "single_template",
        "emb": emb,
        "mask": mask,
        "templates_json_path": os.path.abspath(templates_json_path) if use_file else None,
        "num_templates_per_predicate": counts,
        "use_predicate_level_families": bool(use_predicate_level_families),
    }


def _append_pair_results(
    subject_id: Any,
    object_id: Any,
    subject_obj: Dict[str, Any],
    object_obj: Dict[str, Any],
    predicate_scores: List[Dict[str, Any]],
    gt_relations_map: Dict,
    image_id: Any,
    image_candidates: List[Dict[str, Any]],
    all_relations_info: List[Dict[str, Any]],
    image_relation_idx_holder: List[int],
) -> None:
    ir = image_relation_idx_holder[0]
    has_gt = (subject_id, object_id) in gt_relations_map
    gt_predicates = gt_relations_map.get((subject_id, object_id), [])
    if has_gt:
        for gt_predicate in gt_predicates:
            all_relations_info.append(
                {
                    "relation_idx": -1,
                    "image_id": image_id,
                    "image_relation_idx": ir,
                    "subject_id": subject_id,
                    "object_id": object_id,
                    "subject": subject_obj["class_name"],
                    "object": object_obj["class_name"],
                    "gt_predicate": gt_predicate,
                }
            )
            ir += 1
    image_relation_idx_holder[0] = ir
    relation_idx_start = ir - len(gt_predicates) if has_gt else -1
    for pred_score in predicate_scores:
        is_correct = bool(has_gt and pred_score["predicate"] in gt_predicates)
        relation_idx = -1
        if is_correct and has_gt:
            for idx, gt_pred in enumerate(gt_predicates):
                if gt_pred == pred_score["predicate"]:
                    relation_idx = relation_idx_start + idx
                    break
        image_candidates.append(
            {
                "relation_idx": relation_idx,
                "global_relation_idx": -1,
                "image_id": image_id,
                "subject_id": subject_id,
                "object_id": object_id,
                "subject": subject_obj["class_name"],
                "object": object_obj["class_name"],
                "gt_predicate": gt_predicates[0] if gt_predicates else None,
                "gt_predicates": gt_predicates,
                "predicted_predicate": pred_score["predicate"],
                "similarity": pred_score["similarity"],
                "is_correct": is_correct,
                "has_gt": has_gt,
            }
        )


def process_one_image_api(
    img_data: Dict[str, Any],
    cot_map: Dict,
    pool: EmbeddingServicePool,
    model: str,
    pv_cpu: Dict[str, Any],
    *,
    use_original_query: bool,
    use_image: bool,
    max_workers: int,
) -> Tuple[Any, List[Dict], List[Dict], int, int]:
    image_id = img_data["image_id"]
    image_path = img_data["image_path"]
    objects = img_data["objects"]
    relations = img_data["relations"]

    if not os.path.exists(image_path):
        return image_id, [], [], 0, 0

    need_meta = use_original_query or use_image
    original_width, original_height = 1024, 1024
    if need_meta:
        if Image is None:
            raise RuntimeError("需要 Pillow：pip install pillow")
        try:
            with Image.open(image_path) as im:
                original_width, original_height = im.size
        except Exception:
            return image_id, [], [], 0, 0

    obj_dict = {obj["id"]: obj for obj in objects}
    gt_relations_map: Dict[Tuple[Any, Any], List[str]] = {}
    for relation in relations:
        sid = relation["subject_id"]
        oid = relation["object_id"]
        pred = relation["predicate"]
        gt_relations_map.setdefault((sid, oid), []).append(pred)

    image_candidates: List[Dict[str, Any]] = []
    all_relations_info: List[Dict[str, Any]] = []
    holder = [0]
    missing_cot = 0
    total_pairs_checked = 0

    jobs: List[Dict[str, Any]] = []
    object_ids = list(obj_dict.keys())
    for i, subject_id in enumerate(object_ids):
        for j, object_id in enumerate(object_ids):
            if i == j:
                continue
            subject_obj = obj_dict[subject_id]
            object_obj = obj_dict[object_id]
            subject_name = subject_obj["class_name"].strip()
            object_name = object_obj["class_name"].strip()
            total_pairs_checked += 1
            cot = s3.lookup_cot_description(
                cot_map, image_id, subject_id, object_id, subject_name, object_name
            )
            if not cot or not str(cot).strip():
                missing_cot += 1
                continue
            query_text = s3.build_pair_query_text(
                subject_obj,
                object_obj,
                cot,
                original_width,
                original_height,
                use_original_query,
            )
            jobs.append(
                {
                    "subject_id": subject_id,
                    "object_id": object_id,
                    "subject_obj": subject_obj,
                    "object_obj": object_obj,
                    "query_text": query_text,
                }
            )

    if not jobs:
        return image_id, image_candidates, all_relations_info, missing_cot, total_pairs_checked

    def _embed_job(job: Dict[str, Any]) -> Tuple[Dict[str, Any], List[float]]:
        img_arg = [image_path] if use_image else None
        vec = pool.embed(model, job["query_text"], image_paths=img_arg)
        return job, vec

    workers = max(1, min(max_workers, len(jobs)))
    results: List[Optional[Tuple[Dict[str, Any], List[float]]]] = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_embed_job, jobs[i]): i for i in range(len(jobs))}
        for fut in as_completed(futs):
            idx = futs[fut]
            results[idx] = fut.result()

    for item in results:
        assert item is not None
        job, vec = item
        q = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
        scores_list = s3.batched_predicate_scores_from_embeddings(q, pv_cpu)
        pred_scores = scores_list[0]
        _append_pair_results(
            job["subject_id"],
            job["object_id"],
            job["subject_obj"],
            job["object_obj"],
            pred_scores,
            gt_relations_map,
            image_id,
            image_candidates,
            all_relations_info,
            holder,
        )

    return image_id, image_candidates, all_relations_info, missing_cot, total_pairs_checked


def merge_and_reindex(
    per_image_candidates: Dict[Any, List[Dict[str, Any]]],
) -> Tuple[Dict[Any, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """与 predict_scene_graph_recall_stage3.main 中合并后重分配 relation_idx 一致。"""
    all_relations_info: List[Dict[str, Any]] = []
    global_relation_idx = 0

    for image_id in sorted(per_image_candidates.keys()):
        candidates = per_image_candidates[image_id]
        image_relation_idx = 0
        gt_relations_set = set()
        gt_relations_list: List[Dict[str, Any]] = []
        for cand in candidates:
            if cand["has_gt"] and cand["gt_predicate"]:
                subject_id = cand.get("subject_id", None)
                object_id = cand.get("object_id", None)
                if subject_id is not None and object_id is not None:
                    key = (subject_id, object_id, cand["gt_predicate"])
                else:
                    key = (cand["subject"], cand["object"], cand["gt_predicate"])
                if key not in gt_relations_set:
                    gt_relations_set.add(key)
                    gt_relations_list.append(
                        {
                            "subject_id": subject_id,
                            "object_id": object_id,
                            "subject": cand["subject"],
                            "object": cand["object"],
                            "gt_predicate": cand["gt_predicate"],
                        }
                    )

        image_relation_idx_map: Dict[Tuple, int] = {}
        for rel_info in gt_relations_list:
            if rel_info["subject_id"] is not None and rel_info["object_id"] is not None:
                key = (rel_info["subject_id"], rel_info["object_id"], rel_info["gt_predicate"])
            else:
                key = (rel_info["subject"], rel_info["object"], rel_info["gt_predicate"])
            image_relation_idx_map[key] = global_relation_idx
            all_relations_info.append(
                {
                    "relation_idx": global_relation_idx,
                    "image_id": image_id,
                    "image_relation_idx": image_relation_idx,
                    "subject_id": rel_info["subject_id"],
                    "object_id": rel_info["object_id"],
                    "subject": rel_info["subject"],
                    "object": rel_info["object"],
                    "gt_predicate": rel_info["gt_predicate"],
                }
            )
            global_relation_idx += 1
            image_relation_idx += 1

        for cand in candidates:
            if cand["has_gt"] and cand["gt_predicate"]:
                subject_id = cand.get("subject_id", None)
                object_id = cand.get("object_id", None)
                if subject_id is not None and object_id is not None:
                    key = (subject_id, object_id, cand["gt_predicate"])
                else:
                    key = (cand["subject"], cand["object"], cand["gt_predicate"])
                if key in image_relation_idx_map:
                    rel_idx = image_relation_idx_map[key]
                    cand["relation_idx"] = rel_idx
                    cand["global_relation_idx"] = rel_idx
                else:
                    cand["relation_idx"] = -1
                    cand["global_relation_idx"] = -1
            else:
                cand["relation_idx"] = -1
                cand["global_relation_idx"] = -1

    return per_image_candidates, all_relations_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage3 API：embedding 服务 + 与本地 Stage3 相同评测流程")
    parser.add_argument("--input_file", type=str, default=None)
    parser.add_argument("--stage2_file", type=str, default=None)
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--use_original_query", action="store_true", default=False)
    parser.add_argument("--use_image", action="store_true", default=False)
    parser.add_argument(
        "--predicate_templates_json",
        type=str,
        default=s3.DEFAULT_PREDICATE_TEMPLATES_JSON,
    )
    parser.add_argument("--no_predicate_templates_json", action="store_true")
    parser.add_argument(
        "--no_predicate_level_families",
        action="store_true",
        default=False,
    )
    parser.add_argument("--full_output", action="store_true", default=False)
    parser.add_argument("--api_host", type=str, default=API_HOST)
    parser.add_argument(
        "--api_ports",
        type=str,
        default=None,
        help="逗号分隔端口，默认环境变量 API_PORTS",
    )
    parser.add_argument("--api_key", type=str, default=API_KEY)
    parser.add_argument("--api_model", type=str, default=API_MODEL_NAME)
    parser.add_argument(
        "--api_base_url",
        type=str,
        default=None,
        help="若指定单实例 http://host:port/v1，则忽略 --api_ports",
    )
    parser.add_argument("--api_max_workers", type=int, default=API_MAX_WORKERS)
    args = parser.parse_args()

    input_file = args.input_file or INPUT_FILE
    stage2_file = args.stage2_file or STAGE2_OUTPUT_FILE
    output_file = args.output_file or OUTPUT_FILE

    if args.api_base_url:
        m = re.match(r"http://([^:]+):(\d+)/v1", args.api_base_url.strip())
        if not m:
            print("❌ --api_base_url 需形如 http://HOST:PORT/v1")
            return
        api_host = m.group(1)
        api_ports = [int(m.group(2))]
        print(f"✓ 单实例: {args.api_base_url}")
    else:
        api_host = args.api_host
        ports_s = args.api_ports or API_PORTS_STR
        api_ports = _parse_ports(ports_s)
        print(f"✓ 多实例: host={api_host} ports={api_ports}")

    pool = EmbeddingServicePool(api_host, api_ports, args.api_key)
    model = args.api_model

    tmpl = None if args.no_predicate_templates_json else args.predicate_templates_json
    use_lvl = not args.no_predicate_level_families

    print("📖 加载 Stage2 CoT...")
    cot_map = s3.load_stage2_cot_data(stage2_file)
    print(f"📖 加载数据 {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("🔢 预计算谓词向量（调用 API）...")
    pv = precompute_predicate_vectors_api(
        pool,
        model,
        s3.PREDICATES,
        tmpl,
        use_predicate_level_families=use_lvl,
        max_workers=args.api_max_workers,
    )
    pv_cpu = {"emb": pv["emb"], "mask": pv["mask"]}

    per_image_candidates: Dict[Any, List[Dict[str, Any]]] = {}
    total_missing = 0
    total_checked = 0

    for img_data in tqdm(data, desc="Stage3 图片(API)"):
        iid, cands, _rels, miss, chk = process_one_image_api(
            img_data,
            cot_map,
            pool,
            model,
            pv_cpu,
            use_original_query=args.use_original_query,
            use_image=args.use_image,
            max_workers=args.api_max_workers,
        )
        per_image_candidates[iid] = cands
        total_missing += miss
        total_checked += chk

    per_image_candidates, all_relations_info = merge_and_reindex(per_image_candidates)

    print("\n✅ 预测完成（API）")
    print(f"   总图片数: {len(per_image_candidates)}")
    print(f"   总GT关系数: {len(all_relations_info)}")
    total_candidates = sum(len(v) for v in per_image_candidates.values())
    print(f"   总候选预测数: {total_candidates}")
    print(f"   检查配对数: {total_checked}  缺CoT: {total_missing}")

    recall_results = s3.calculate_average_recall_at_k(per_image_candidates, k=50)
    mean_recall_results = s3.calculate_mean_recall_per_predicate(
        per_image_candidates, s3.PREDICATES, k=50
    )

    per_image_top100: Dict[Any, List[Dict[str, Any]]] = {}
    per_image_all: Dict[Any, List[Dict[str, Any]]] = {}
    total_all_rows = 0

    if args.full_output:
        for image_id, candidates in per_image_candidates.items():
            sc = sorted(candidates, key=lambda x: x["similarity"], reverse=True)
            per_image_top100[image_id] = sc[: min(100, len(sc))]
            per_image_all[image_id] = sc
            total_all_rows += len(sc)
    else:
        for image_id, candidates in per_image_candidates.items():
            lite = s3.collapse_to_pair_top1_minimal(candidates, exclude_no_relation=True)
            per_image_all[image_id] = lite
            total_all_rows += len(lite)

    ibs = args.api_max_workers
    summary_common: Dict[str, Any] = {
        "evaluation_method": "stage3-with-cot",
        "framework": "ms-swift-embedding-api",
        "save_format": "full" if args.full_output else "lite",
        "stage2_file": stage2_file,
        "use_original_query": args.use_original_query,
        "use_image": args.use_image,
        "predicate_templates_json": None if args.no_predicate_templates_json else args.predicate_templates_json,
        "use_predicate_level_families": False
        if args.no_predicate_templates_json
        else (not args.no_predicate_level_families),
        "predicate_probe": "multi_template_max_sim",
        "api_host": api_host,
        "api_ports": api_ports,
        "api_model": model,
        "api_max_workers": ibs,
        "total_images": len(per_image_candidates),
        "total_gt_relations": len(all_relations_info),
        "total_candidates": total_candidates,
        "total_predicate_level_candidates": total_candidates,
        "total_rows_in_per_image_all": total_all_rows,
        "avg_recall@50": recall_results["avg_recall@k"],
        "mean_recall@50": mean_recall_results["mean_recall@k"],
        "total_recalled_relations": recall_results["total_recalled_relations"],
        "num_valid_predicates": mean_recall_results["num_valid_predicates"],
        "images_with_insufficient_candidates": recall_results["images_with_insufficient_candidates"],
        "missing_cot_count": total_missing,
        "total_pairs_checked": total_checked,
    }

    if args.full_output:
        summary_common["total_top100_candidates"] = sum(len(v) for v in per_image_top100.values())
        out = {
            "summary": summary_common,
            "per_image_results": recall_results["per_image_results"],
            "mean_recall_per_predicate": mean_recall_results["per_predicate_recall"],
            "all_relations": all_relations_info,
            "per_image_top100_candidates": per_image_top100,
            "per_image_all_candidates": per_image_all,
        }
    else:
        out = {"summary": summary_common, "per_image_all_candidates": per_image_all}

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"💾 已写入: {output_file}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("中断")
    except Exception as e:
        print(traceback.format_exc())
        print(f"❌ {e}")
        sys.exit(1)
