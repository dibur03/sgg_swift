"""
第二阶段：基于第一阶段的高置信度relation结果，生成详细的relation描述（CoT风格）
输入：第一阶段的结果文件（predict_scene_graph_recall.py的输出）
输出：包含生成描述的完整结果

主要功能：
- 为每张图片的每个pair调用一次prompt
- prompt中包含该pair的候选谓词的相对排名（最多10个，按相似度排序）
- 基于相对排名，生成尽可能长的CoT风格的关系描述和总结

通过调用部署了vllm服务的API进行推理（使用 ThreadPoolExecutor 优化）

变体（不依赖一阶段过滤后的 pair）：
- 使用 --distance_filtered_pairs：pair 仅来自与 predict_scene_graph_recall_stage1.py 相同的
  「距离过滤」JSON（--filtered_pairs_file），不使用 stage1 embedding / no-relation 筛后的列表。
  亦可 --disable_distance_filter 得到全 N*(N-1) pair（与 stage1 该开关语义一致）。
  实现逻辑复用 generate_relation_stage2_api_thread_distance_pairs 模块。
"""

import json
from PIL import Image
from tqdm import tqdm
import os
import sys
import warnings
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import time
import traceback
import base64
import threading
from threading import Lock

try:
    from openai import OpenAI
except ImportError:
    print("请安装 openai 库: pip install openai")
    exit(1)

# ========== 配置 ==========
# 第一阶段结果文件（输入）
STAGE1_RESULT_FILE = "/public/home/xiaojw2025/Data/embedding_similarity/qwen3vl_embedding/result_recall_2000_filter_01_norelation_filter_15.json"

# 原始输入数据文件（用于获取图片路径和物体bbox信息）
INPUT_DATA_FILE = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_5000_images.json"

# 第二阶段输出文件
STAGE2_OUTPUT_FILE = "/public/home/xiaojw2025/Data/stage2/qwen3_vl_4b/qwen3vl4b_qwen3emb_5000_alltop1_v2.json"

# API配置 - 多实例负载均衡
API_MODEL_NAME = "Qwen3-VL-4B-Instruct"
API_HOST = "hexm01"
API_PORTS = [8891, 8892, 8893, 8894]  # 4个独立实例的端口
API_BASE_URL = f"http://{API_HOST}:{API_PORTS[0]}/v1"  # 默认URL（向后兼容）
API_KEY = "dummy-key"  # vllm服务通常不需要真实的API密钥

# 生成参数
MAX_NEW_TOKENS = 2048
TEMPERATURE = 0.7
TOP_K_RELATIONS = 10  # 已废弃：现在使用top100中的所有候选谓词及其排序名次
SAVE_INTERVAL = 50  # 每处理50个配对保存一次
API_TIMEOUT = 120  # API调用超时时间（秒）
API_MAX_RETRIES = 3  # API调用最大重试次数

# VG150 默认谓词列表（用于 all_combinations 模式，无 stage1 候选时使用）
DEFAULT_PREDICATES = [
    "above", "across", "against", "along", "and", "at", "attached to", "behind",
    "belonging to", "between", "carrying", "covered in", "covering", "eating",
    "flying in", "for", "from", "growing on", "hanging from", "has", "holding",
    "in", "in front of", "laying on", "looking at", "lying on", "made of",
    "mounted on", "near", "of", "on", "on back of", "over", "painted on",
    "parked on", "part of", "playing", "riding", "says", "sitting on",
    "standing on", "to", "under", "using", "walking in", "walking on",
    "watching", "wearing", "wears", "with"
]

# ========================

def encode_image_to_base64(image_path: str) -> str:
    """
    将图片文件编码为 base64 字符串
    
    Args:
        image_path: 图片文件路径
    
    Returns:
        base64 编码的图片字符串
    """
    try:
        with open(image_path, 'rb') as image_file:
            image_data = image_file.read()
            base64_image = base64.b64encode(image_data).decode('utf-8')
            # 根据文件扩展名确定 MIME 类型
            ext = os.path.splitext(image_path)[1].lower()
            mime_type_map = {
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg',
                '.png': 'image/png',
                '.gif': 'image/gif',
                '.webp': 'image/webp'
            }
            mime_type = mime_type_map.get(ext, 'image/jpeg')
            return f"data:{mime_type};base64,{base64_image}"
    except Exception as e:
        raise Exception(f"无法读取图片 {image_path}: {str(e)}")


class RoundRobinLoadBalancer:
    """
    线程安全的轮询负载均衡器（带客户端池）
    用于在多个 vLLM 实例之间分发请求
    """
    def __init__(self, host, ports, api_key):
        """
        初始化负载均衡器
        
        Args:
            host: API 主机地址
            ports: 端口列表
            api_key: API密钥
        """
        self.host = host
        self.ports = ports
        self.current = 0
        self.lock = Lock()
        self.request_count = {port: 0 for port in ports}  # 跟踪每个端口的请求数
        
        # 创建客户端池（每个URL一个客户端，避免重复创建）
        self.client_pool = {}
        for port in ports:
            url = f"http://{host}:{port}/v1"
            self.client_pool[url] = OpenAI(api_key=api_key, base_url=url)
    
    def get_next_url(self):
        """
        获取下一个 API URL（轮询方式）
        
        Returns:
            str: API URL
        """
        with self.lock:
            port = self.ports[self.current]
            self.current = (self.current + 1) % len(self.ports)
            self.request_count[port] += 1
            return f"http://{self.host}:{port}/v1"
    
    def get_client(self, url):
        """
        获取指定URL的客户端
        
        Args:
            url: API URL
        
        Returns:
            OpenAI: 客户端实例
        """
        return self.client_pool.get(url)
    
    def get_all_urls(self):
        """
        获取所有可用的 URL 列表（用于故障转移）
        
        Returns:
            list: 所有 API URL 列表
        """
        return [f"http://{self.host}:{port}/v1" for port in self.ports]
    
    def get_current_port(self):
        """
        获取当前使用的端口（用于调试）
        
        Returns:
            int: 端口号
        """
        with self.lock:
            return self.ports[(self.current - 1) % len(self.ports)]
    
    def get_stats(self):
        """
        获取负载均衡统计信息
        
        Returns:
            dict: 每个端口的请求计数
        """
        with self.lock:
            return dict(self.request_count)


def normalize_bbox_for_generation(bbox, width, height):
    """将bbox坐标归一化到[0, 1000)范围（用于生成模型）"""
    x1, y1, x2, y2 = bbox
    norm_x1 = int((x1 / width) * 1000)
    norm_y1 = int((y1 / height) * 1000)
    norm_x2 = int((x2 / width) * 1000)
    norm_y2 = int((y2 / height) * 1000)
    
    norm_x1 = max(0, min(norm_x1, 999))
    norm_y1 = max(0, min(norm_y1, 999))
    norm_x2 = max(0, min(norm_x2, 999))
    norm_y2 = max(0, min(norm_y2, 999))
    
    norm_x1, norm_x2 = min(norm_x1, norm_x2), max(norm_x1, norm_x2)
    norm_y1, norm_y2 = min(norm_y1, norm_y2), max(norm_y1, norm_y2)
    
    if norm_x1 == norm_x2:
        norm_x2 = min(norm_x1 + 1, 999)
    if norm_y1 == norm_y2:
        norm_y2 = min(norm_y1 + 1, 999)
    
    return [norm_x1, norm_y1, norm_x2, norm_y2]


def build_prompt(subject_obj, object_obj, ranked_predicates, original_width, original_height):
    """
    构建生成prompt，包含候选谓词的相对排名（最多10个）
    
    Args:
        subject_obj: 主体对象信息
        object_obj: 客体对象信息
        ranked_predicates: list of str，谓词列表（已按相似度排序，最多10个）
        original_width: 图片宽度
        original_height: 图片高度
    """
    # 归一化bbox
    subject_norm_bbox = normalize_bbox_for_generation(
        subject_obj['bbox'], original_width, original_height
    )
    object_norm_bbox = normalize_bbox_for_generation(
        object_obj['bbox'], original_width, original_height
    )
    
    # 格式化bbox字符串（简化格式：x1, y1, x2, y2）
    subject_bbox_str = f"{subject_norm_bbox[0]}, {subject_norm_bbox[1]}, {subject_norm_bbox[2]}, {subject_norm_bbox[3]}"
    object_bbox_str = f"{object_norm_bbox[0]}, {object_norm_bbox[1]}, {object_norm_bbox[2]}, {object_norm_bbox[3]}"
    
    # 构建候选谓词的相对排名列表（1, 2, 3...）
    predicates_text = []
    for idx, predicate in enumerate(ranked_predicates, 1):
        predicates_text.append(f"{idx}. {predicate}")
    
    predicates_text_str = "\n".join(predicates_text)
    
    prompt_text = (
        # --- 1. 数据输入部分 (保持原样，利用 Qwen-VL 的定位能力) ---
        f"In this image, there are two objects:\n"
        f"- <|object_ref_start|>{subject_obj['class_name']}<|object_ref_end|> at <|box_start|>({subject_bbox_str})<|box_end|>\n"
        f"- <|object_ref_start|>{object_obj['class_name']}<|object_ref_end|> at <|box_start|>({object_bbox_str})<|box_end|>\n\n"
        # --- 2. 指令部分 (强制结构化输出) ---
        f"Based on the image, please analyze the predicate relationship.\n"
        f"IMPORTANT: You must strictly follow the format below using the specific headers enclosed in brackets. Do not output any conversational filler.\n\n"
        f"<VISUAL_EVIDENCE>\n"
        f"Describe the spatial layout and visual details.Focus primarily on the two objects mentioned above.</VISUAL_EVIDENCE>\n"
        f"<REASONING_THINKING>\n"
        f"Provide step-by-step logical reasoning. Connect the visual evidence to the most likely relationship. Explain the interaction mechanism.Explain the interaction mechanism.Fully consider the relationships between objects.</REASONING_THINKING>\n"
        f"<FINAL_SUMMARY>\n"
        f"State the final relationship predicate in a 'subject predicate object' format and a brief summary sentence describing the interaction.</FINAL_SUMMARY>\n"
    )
    
    return prompt_text


def parse_generated_text(generated_text):
    """
    从生成的文本中解析CoT风格的描述
    
    Args:
        generated_text: 模型生成的完整文本（CoT风格的描述）
    
    Returns:
        str: 解析后的描述文本
    """
    # 直接返回生成的文本，因为CoT风格的输出应该是一个完整的描述
    # 如果文本为空或太短，返回错误信息
    description = generated_text.strip()
    
    if not description or len(description) < 10:
        return f"Failed to parse description (text too short: {description[:100]}...)"
    
    return description


def generate_relation_for_pair_api(load_balancer, image_path, pair_data, 
                                   original_width, original_height,
                                   model_name=API_MODEL_NAME,
                                   max_tokens=MAX_NEW_TOKENS,
                                   temperature=TEMPERATURE,
                                   timeout=API_TIMEOUT,
                                   max_retries=API_MAX_RETRIES):
    """
    为一个配对生成CoT风格的详细描述（使用API调用，支持负载均衡和故障转移）
    
    Args:
        load_balancer: RoundRobinLoadBalancer实例（包含客户端池）
        image_path: 图片路径
        pair_data: 配对数据，包含:
            - subject_obj: 主体对象信息
            - object_obj: 客体对象信息
            - ranked_predicates: 候选谓词列表（已按相似度排序，最多10个）
        original_width: 图片宽度
        original_height: 图片高度
        model_name: API模型名称
        max_tokens: 最大生成token数
        temperature: 温度参数
        timeout: API超时时间
        max_retries: 最大重试次数
    
    Returns:
        dict: 包含generated_description的结果
    """
    try:
        # 构建包含排序名次的prompt
        prompt_text = build_prompt(
            pair_data['subject_obj'], 
            pair_data['object_obj'], 
            pair_data['ranked_predicates'],
            original_width, 
            original_height
        )
        
        # 编码图片为base64
        base64_image = encode_image_to_base64(image_path)
        
        # 构建消息内容（符合OpenAI API格式）
        content = [
            {
                "type": "text",
                "text": prompt_text
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": base64_image
                }
            }
        ]
        
        # 首先使用负载均衡器获取一个URL（轮询）
        primary_url = load_balancer.get_next_url()
        all_urls = load_balancer.get_all_urls()
        
        # 将主URL放在第一个位置，其他URL作为故障转移备选
        urls_to_try = [primary_url] + [url for url in all_urls if url != primary_url]
        
        generated_text = ""
        last_error = None
        
        # 尝试所有可用的端口（首选轮询选中的，失败时故障转移）
        for url_idx, base_url in enumerate(urls_to_try):
            # 从客户端池获取客户端（避免重复创建）
            client = load_balancer.get_client(base_url)
            if client is None:
                continue
            
            # 对当前URL进行重试
            for attempt in range(max_retries):
                try:
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {"role": "user", "content": content}
                        ],
                        max_tokens=max_tokens * 2,  # CoT风格需要更多tokens
                        temperature=temperature,
                        timeout=timeout
                    )
                    generated_text = response.choices[0].message.content
                    
                    # 成功生成，解析并返回
                    description = parse_generated_text(generated_text)
                    return {
                        'generated_description': description
                    }
                    
                except Exception as e:
                    last_error = e
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)  # 指数退避
                        continue
                    else:
                        # 当前URL的所有重试都失败，尝试下一个URL
                        break
        
        # 所有URL都失败
        raise Exception(f"所有API端点都失败，最后错误: {str(last_error)}")
        
    except Exception as e:
        # 返回错误结果
        return {
            'generated_description': f"生成失败: {str(e)}"
        }


def load_existing_results(output_path):
    """加载已存在的结果"""
    if os.path.exists(output_path):
        try:
            with open(output_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return None
    return None


def get_processed_pairs(existing_results):
    """从已存在结果中提取已处理的配对（使用物体ID区分同名物体）"""
    processed_pairs = set()
    if existing_results and 'results' in existing_results:
        for result in existing_results['results']:
            # 优先使用物体ID，如果没有则使用类别名（向后兼容）
            subject_id = result.get('subject_id', None)
            object_id = result.get('object_id', None)
            if subject_id is not None and object_id is not None:
                pair_key = (result['image_id'], subject_id, object_id)
            else:
                pair_key = (result['image_id'], result['subject'], result['object'])
            processed_pairs.add(pair_key)
    return processed_pairs


def process_single_pair(pair_data, load_balancer, max_tokens, temperature, timeout, max_retries):
    """
    处理单个配对（线程安全）
    
    Args:
        pair_data: 配对数据
        load_balancer: RoundRobinLoadBalancer实例（包含客户端池，线程安全）
        其他参数: 生成参数
    
    Returns:
        tuple: (success, result_or_error)
    """
    try:
        image_path = pair_data['image_path']
        if not os.path.exists(image_path):
            return False, "图片不存在"
        
        with Image.open(image_path) as img:
            original_width, original_height = img.size
        
        # 生成CoT风格的详细描述（使用API，支持负载均衡和故障转移）
        stage2_results = generate_relation_for_pair_api(
            load_balancer, image_path, pair_data,
            original_width, original_height,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries
        )
        
        result = {
            'image_id': pair_data['image_id'],
            'subject_id': pair_data.get('subject_id', None),
            'object_id': pair_data.get('object_id', None),
            'subject': pair_data['subject'],
            'object': pair_data['object'],
            'ranked_predicates': pair_data['ranked_predicates'],
            'stage2_generated_description': stage2_results['generated_description'],
            'has_gt': pair_data.get('has_gt', False),
            'gt_predicates': pair_data.get('gt_predicates', [])
        }
        
        return True, result
        
    except Exception as e:
        return False, str(e)


def inference_with_thread_pool(all_pairs, api_host, api_ports, api_key, api_model_name,
                               output_path, max_workers=24, max_tokens=MAX_NEW_TOKENS,
                               temperature=TEMPERATURE, timeout=API_TIMEOUT,
                               max_retries=API_MAX_RETRIES):
    """
    使用 ThreadPoolExecutor 执行推理（支持负载均衡）
    
    Args:
        all_pairs: 所有配对数据
        api_host: API主机地址
        api_ports: API端口列表
        api_key: API密钥
        api_model_name: 模型名称
        output_path: 输出路径
        max_workers: 最大线程数
        其他参数: 生成参数
    """
    start_time = time.time()
    
    # 创建负载均衡器（线程安全，带客户端池）
    load_balancer = RoundRobinLoadBalancer(api_host, api_ports, api_key)
    print(f"✓ 创建负载均衡器: {len(api_ports)} 个API端点（复用客户端连接）")
    for port in api_ports:
        print(f"  - http://{api_host}:{port}/v1")
    
    # 检查断点续传
    existing_results = load_existing_results(output_path)
    processed_pairs = get_processed_pairs(existing_results)
    
    if processed_pairs:
        print(f"✓ 发现已处理结果: {len(processed_pairs)} 个配对")
    
    # 过滤未处理的配对
    unprocessed_pairs = []
    for p in all_pairs:
        subject_id = p.get('subject_id', None)
        object_id = p.get('object_id', None)
        if subject_id is not None and object_id is not None:
            pair_key = (p['image_id'], subject_id, object_id)
        else:
            pair_key = (p['image_id'], p['subject'], p['object'])
        if pair_key not in processed_pairs:
            unprocessed_pairs.append(p)
    
    if not unprocessed_pairs:
        print("✓ 所有配对已处理完成")
        return
    
    print(f"✓ 剩余未处理配对: {len(unprocessed_pairs)} 个")
    
    # 加载已有结果
    all_results = existing_results.get('results', []) if existing_results else []
    
    # 线程安全的计数器和锁
    processed_count = len(processed_pairs)
    error_count = 0
    results_lock = Lock()
    
    # 使用 ThreadPoolExecutor
    print(f"\n🚀 启动线程池推理 ({max_workers} 个线程)")
    print("=" * 80)
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_pair = {
            executor.submit(
                process_single_pair, 
                pair_data, 
                load_balancer,
                max_tokens, 
                temperature, 
                timeout, 
                max_retries
            ): pair_data 
            for pair_data in unprocessed_pairs
        }
        
        # 使用 tqdm 显示进度
        with tqdm(total=len(unprocessed_pairs), desc="处理配对", ncols=120) as pbar:
            for future in as_completed(future_to_pair):
                success, result_or_error = future.result()
                
                with results_lock:
                    if success:
                        all_results.append(result_or_error)
                        processed_count += 1
                    else:
                        error_count += 1
                    
                    # 定期保存
                    if processed_count % SAVE_INTERVAL == 0:
                        output_data = {
                            'summary': {
                                'total_pairs': len(all_results),
                                'processed_pairs': processed_count,
                                'error_count': error_count
                            },
                            'results': all_results
                        }
                        temp_output_path = output_path.replace('.json', '_temp.json')
                        with open(temp_output_path, 'w', encoding='utf-8') as f:
                            json.dump(output_data, f, indent=2, ensure_ascii=False)
                
                pbar.update(1)
                pbar.set_postfix({
                    'processed': processed_count,
                    'errors': error_count,
                    'time': f"{(time.time() - start_time)/60:.1f}min"
                })
    
    # 保存最终结果
    output_data = {
        'summary': {
            'total_pairs': len(all_results),
            'processed_pairs': processed_count,
            'error_count': error_count,
            'top_k_relations': TOP_K_RELATIONS,
            'generation_max_tokens': MAX_NEW_TOKENS,
            'generation_temperature': TEMPERATURE,
            'max_workers': max_workers
        },
        'results': all_results
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    total_time = time.time() - start_time
    
    # 打印负载均衡统计
    lb_stats = load_balancer.get_stats()
    
    print(f"\n✅ 推理完成！")
    print(f"总配对数: {len(all_results)}")
    print(f"成功处理: {processed_count}")
    print(f"失败数: {error_count}")
    print(f"总耗时: {total_time/60:.2f}分钟")
    print(f"线程数: {max_workers}")
    print(f"\n📊 负载均衡统计:")
    for port, count in sorted(lb_stats.items()):
        percentage = (count / sum(lb_stats.values()) * 100) if sum(lb_stats.values()) > 0 else 0
        print(f"  端口 {port}: {count} 次请求 ({percentage:.1f}%)")


def _derive_top100_from_per_image_candidates(per_image_candidates, top_k=100):
    """
    与 SGCLS Stage2 参考实现一致：
    取每张图 top-K 个 **candidate 条目**（按 similarity 排序），而非 top-K 个 unique pair。
    每个 candidate = (pair, predicate)，同一 pair 可有多个谓词条目；
    top 100 条目通常对应约 20-30 个 unique pair，总 pair 数约 6w（与以前一致）。
    """
    result = {}
    for image_id, candidates in per_image_candidates.items():
        sorted_candidates = sorted(candidates, key=lambda x: x.get('similarity', 0), reverse=True)
        top_candidates = sorted_candidates[:min(top_k, len(sorted_candidates))]
        result[image_id] = top_candidates
    return result


def prepare_data_for_inference(stage1_data, input_data_map, all_pairs_only=False, verbose=True):
    """
    准备推理数据。

    Args:
        stage1_data: 第一阶段结果
        input_data_map: 原始输入数据 (image_id -> 图片信息)
        all_pairs_only: 若为 True，推理一阶段输出的所有 pair（per_image_all_candidates）；
                        若为 False，仅推理 top100 中出现过的 pair（原逻辑）
        verbose: 是否打印进度（避免长时间无输出被误认为卡住）
    """
    _t0 = time.time()
    per_image_top100 = stage1_data.get('per_image_top100_candidates', {})
    per_image_all = stage1_data.get('per_image_all_candidates', {})
    per_image_candidates = stage1_data.get('per_image_candidates', {})

    # 兼容 Stage1 SGCLS 适配器：其输出 per_image_candidates，无 per_image_top100/per_image_all
    if not per_image_top100 and not per_image_all and per_image_candidates:
        if verbose:
            print(f"    [准备数据] 检测到 Stage1 SGCLS 格式 (per_image_candidates)，共 {len(per_image_candidates)} 张图")
        if all_pairs_only:
            per_image_all = per_image_candidates
            per_image_candidates = per_image_all
            n_images = len(per_image_all)
            if verbose:
                print(f"    [准备数据] 使用 Stage1 过滤后（no-rel+topK）的全部 pair，不进行 top100 选取")
        else:
            per_image_top100 = _derive_top100_from_per_image_candidates(per_image_candidates, top_k=100)
            per_image_candidates = per_image_top100
            n_images = len(per_image_top100)
            if verbose:
                print(f"    [准备数据] 已从 per_image_candidates 派生每图 top100 candidate 条目（与 SGCLS 参考实现一致，约 20-30 pair/图），共 {n_images} 张图")
    else:
        # PredCls：与 analyze_filter_pipeline.py Step 3 逻辑保持一致
        # 始终从过滤后的 per_image_all 重新派生 top100（覆盖 Stage1 保存的 per_image_top100）
        if not all_pairs_only and per_image_all:
            per_image_top100 = _derive_top100_from_per_image_candidates(per_image_all, top_k=100)
            if verbose:
                print(f"    [准备数据] 已从 per_image_all_candidates（过滤后）派生每图 top100，共 {len(per_image_top100)} 张图")
        elif not all_pairs_only:
            # 无 per_image_all 时回退到已保存的 top100（向后兼容 SGCLS）
            if verbose and per_image_top100:
                print(f"    [准备数据] 使用 Stage1 保存的 per_image_top100_candidates，共 {len(per_image_top100)} 张图")
        n_images = len(per_image_top100) if not all_pairs_only else len(per_image_all) if per_image_all else len(per_image_top100)

    if verbose:
        print(f"    [准备数据] 数据源共 {n_images} 张图，正在构建 lookup...")
    
    def _resolve_img(image_id):
        if image_id in input_data_map:
            return input_data_map[image_id]
        if str(image_id) in input_data_map:
            return input_data_map[str(image_id)]
        if isinstance(image_id, str) and image_id.isdigit() and int(image_id) in input_data_map:
            return input_data_map[int(image_id)]
        return None
    
    def _build_lookup_from_candidates(per_image_candidates):
        """从 stage1 候选构建 (image_id, subject_id, object_id) -> {ranked_predicates, has_gt, gt_predicates} 的查找表"""
        lookup = {}
        for image_id, candidates in per_image_candidates.items():
            pair_candidates = {}
            for candidate in candidates:
                subject_id = candidate.get('subject_id', None)
                object_id = candidate.get('object_id', None)
                subject = candidate['subject']
                object_name = candidate['object']
                predicate = candidate.get('predicted_predicate', 'no relation')
                pair_key = (subject_id, object_id) if (subject_id is not None and object_id is not None) else (subject, object_name)
                if pair_key not in pair_candidates:
                    pair_candidates[pair_key] = {'candidates': [], 'subject_id': subject_id, 'object_id': object_id,
                                                 'subject': subject, 'object': object_name, 'has_gt': False, 'gt_predicates': []}
                if predicate != 'no relation':
                    pair_candidates[pair_key]['candidates'].append({'predicate': predicate, 'similarity': candidate.get('similarity', 0)})
                pair_candidates[pair_key]['has_gt'] = pair_candidates[pair_key]['has_gt'] or candidate.get('has_gt', False)
                pair_candidates[pair_key]['gt_predicates'] = candidate.get('gt_predicates', [])
            for pair_key, pd in pair_candidates.items():
                key = (str(image_id), pair_key[0], pair_key[1])
                cand_sorted = sorted(pd['candidates'], key=lambda x: x['similarity'], reverse=True)[:10]
                lookup[key] = {
                    'ranked_predicates': [c['predicate'] for c in cand_sorted],
                    'has_gt': pd['has_gt'],
                    'gt_predicates': pd['gt_predicates']
                }
        return lookup
    
    # 根据 all_pairs_only 选择数据源
    if all_pairs_only:
        if not per_image_all:
            if verbose:
                print("    ⚠️  stage1 结果中无 per_image_all_candidates，回退到 per_image_top100_candidates")
            per_image_candidates = per_image_top100
        else:
            per_image_candidates = per_image_all
            if verbose:
                print(f"    [准备数据] 使用 per_image_all_candidates（一阶段输出的所有 pair）")
    else:
        per_image_candidates = per_image_top100
    
    pair_lookup = _build_lookup_from_candidates(per_image_candidates)
    if verbose:
        print(f"    [准备数据] lookup 构建完成，耗时 {time.time() - _t0:.1f}s，共 {len(pair_lookup)} 个 pair 条目")
    all_pairs = []
    
    if all_pairs_only and per_image_all:
        # 推理一阶段输出的所有 pair：从 per_image_all_candidates 提取
        for img_idx, (image_id, candidates) in enumerate(per_image_candidates.items()):
            if verbose and n_images > 50 and (img_idx + 1) % 200 == 0:
                print(f"    [准备数据] 已处理 {img_idx + 1}/{n_images} 张图，当前 pair 数 {len(all_pairs)}，耗时 {time.time() - _t0:.1f}s")
            img_data = _resolve_img(image_id)
            if img_data is None:
                continue
            image_path = img_data['image_path']
            objects = img_data['objects']
            obj_dict_by_name = {obj['class_name']: obj for obj in objects}
            obj_dict_by_id = {obj['id']: obj for obj in objects}
            pair_candidates = {}
            for candidate in candidates:
                subject_id = candidate.get('subject_id', None)
                object_id = candidate.get('object_id', None)
                subject = candidate['subject']
                object_name = candidate['object']
                predicate = candidate.get('predicted_predicate', 'no relation')
                pair_key = (subject_id, object_id) if (subject_id is not None and object_id is not None) else (subject, object_name)
                if pair_key not in pair_candidates:
                    pair_candidates[pair_key] = {
                        'candidates': [], 'subject_id': subject_id, 'object_id': object_id,
                        'subject': subject, 'object': object_name
                    }
                if predicate != 'no relation':
                    pair_candidates[pair_key]['candidates'].append({
                        'predicate': predicate,
                        'similarity': candidate.get('similarity', 0)
                    })
            pair_gt_lookup = {}
            for c in candidates:
                pk = (c.get('subject_id'), c.get('object_id')) if (c.get('subject_id') is not None and c.get('object_id') is not None) else (c['subject'], c['object'])
                if pk not in pair_gt_lookup:
                    pair_gt_lookup[pk] = (c.get('has_gt', False), c.get('gt_predicates', []))
            for pair_key, pair_data in pair_candidates.items():
                if not pair_data['candidates']:
                    continue
                subject_id = pair_data['subject_id']
                object_id = pair_data['object_id']
                subject_name = pair_data['subject']
                object_name = pair_data['object']
                if subject_id is not None and object_id is not None:
                    if subject_id not in obj_dict_by_id or object_id not in obj_dict_by_id:
                        continue
                    subject_obj = obj_dict_by_id[subject_id]
                    object_obj = obj_dict_by_id[object_id]
                else:
                    if subject_name not in obj_dict_by_name or object_name not in obj_dict_by_name:
                        continue
                    subject_obj = obj_dict_by_name[subject_name]
                    object_obj = obj_dict_by_name[object_name]
                    subject_id = subject_obj.get('id', None)
                    object_id = object_obj.get('id', None)
                candidates_sorted = sorted(pair_data['candidates'], key=lambda x: x['similarity'], reverse=True)
                ranked_predicates = [item['predicate'] for item in candidates_sorted[:10]]
                pair_key_gt = (subject_id, object_id) if (subject_id is not None and object_id is not None) else (subject_name, object_name)
                has_gt, gt_predicates = pair_gt_lookup.get(pair_key_gt, (False, []))
                all_pairs.append({
                    'image_id': image_id,
                    'image_path': image_path,
                    'subject_id': subject_id,
                    'object_id': object_id,
                    'subject': subject_name,
                    'object': object_name,
                    'subject_obj': subject_obj,
                    'object_obj': object_obj,
                    'ranked_predicates': ranked_predicates,
                    'has_gt': has_gt,
                    'gt_predicates': gt_predicates
                })
        if verbose:
            print(f"    [准备数据] 全部完成，共 {len(all_pairs)} 个配对，总耗时 {time.time() - _t0:.1f}s")
        return all_pairs
    
    # 原逻辑：仅推理 top100 中出现过的 pair
    # 注意：不再在此处对每张图调用 os.path.exists，避免 NFS/网络盘上 2000 次 stat 导致长时间卡住；
    # 缺失图片会在 inference 时在 process_single_pair 中报错跳过。
    for img_idx, (image_id, top100_candidates) in enumerate(per_image_top100.items()):
        if verbose and n_images > 50 and (img_idx + 1) % 200 == 0:
            print(f"    [准备数据] 已处理 {img_idx + 1}/{n_images} 张图，当前 pair 数 {len(all_pairs)}，耗时 {time.time() - _t0:.1f}s")
        img_data = _resolve_img(image_id)
        if img_data is None:
            continue
        image_path = img_data['image_path']
        objects = img_data['objects']
        obj_dict_by_name = {obj['class_name']: obj for obj in objects}
        obj_dict_by_id = {obj['id']: obj for obj in objects}
        # 每张图预先构建 (pair_key -> has_gt, gt_predicates)，避免对每个 pair 线性扫描 top100
        pair_gt_lookup = {}
        for candidate in top100_candidates:
            pk = (candidate.get('subject_id'), candidate.get('object_id')) if (candidate.get('subject_id') is not None and candidate.get('object_id') is not None) else (candidate['subject'], candidate['object'])
            pair_gt_lookup[pk] = (candidate.get('has_gt', False), candidate.get('gt_predicates', []))
        pair_candidates = {}
        for candidate in top100_candidates:
            subject_id = candidate.get('subject_id', None)
            object_id = candidate.get('object_id', None)
            subject = candidate['subject']
            object_name = candidate['object']
            predicate = candidate.get('predicted_predicate', 'no relation')
            pair_key = (subject_id, object_id) if (subject_id is not None and object_id is not None) else (subject, object_name)
            if pair_key not in pair_candidates:
                pair_candidates[pair_key] = {
                    'candidates': [], 'subject_id': subject_id, 'object_id': object_id,
                    'subject': subject, 'object': object_name
                }
            if predicate != 'no relation':
                pair_candidates[pair_key]['candidates'].append({
                    'predicate': predicate,
                    'similarity': candidate.get('similarity', 0)
                })
        for pair_key, pair_data in pair_candidates.items():
            candidates = pair_data['candidates']
            subject_id = pair_data['subject_id']
            object_id = pair_data['object_id']
            subject_name = pair_data['subject']
            object_name = pair_data['object']
            # 不再跳过仅有 no-relation 的 pair，与 analyze_filter_pipeline Step 3 统计一致
            if subject_id is not None and object_id is not None:
                if subject_id not in obj_dict_by_id or object_id not in obj_dict_by_id:
                    continue
                subject_obj = obj_dict_by_id[subject_id]
                object_obj = obj_dict_by_id[object_id]
            else:
                if subject_name not in obj_dict_by_name or object_name not in obj_dict_by_name:
                    continue
                subject_obj = obj_dict_by_name[subject_name]
                object_obj = obj_dict_by_name[object_name]
                subject_id = subject_obj.get('id', None)
                object_id = object_obj.get('id', None)
            candidates_sorted = sorted(candidates, key=lambda x: x['similarity'], reverse=True)
            top_predicates = candidates_sorted[:10]
            ranked_predicates = [item['predicate'] for item in top_predicates] if top_predicates else ['no relation']
            pair_key_gt = (subject_id, object_id) if (subject_id is not None and object_id is not None) else (subject_name, object_name)
            has_gt, gt_predicates = pair_gt_lookup.get(pair_key_gt, (False, []))
            all_pairs.append({
                'image_id': image_id,
                'image_path': image_path,
                'subject_id': subject_id,
                'object_id': object_id,
                'subject': subject_name,
                'object': object_name,
                'subject_obj': subject_obj,
                'object_obj': object_obj,
                'ranked_predicates': ranked_predicates,
                'has_gt': has_gt,
                'gt_predicates': gt_predicates
            })
    
    if verbose:
        print(f"    [准备数据] 全部完成，共 {len(all_pairs)} 个配对，总耗时 {time.time() - _t0:.1f}s")
    return all_pairs


def prepare_data_from_raw_all_combinations(input_data, default_predicates=None, verbose=True):
    """
    从原始输入数据构建所有物体对的组合，用于推理（不依赖 stage1 结果）。
    
    对每张图片，生成所有 N*(N-1) 个 (subject, object) 配对，其中 subject != object。
    使用默认谓词列表作为 ranked_predicates（无 stage1 相似度排序时）。
    
    Args:
        input_data: 原始输入数据列表，每项包含 image_id, image_path, objects, relations
        default_predicates: 默认谓词列表，用于 ranked_predicates（最多取前10个）
        verbose: 是否打印进度
    
    Returns:
        list: 与 prepare_data_for_inference 相同格式的配对列表
    """
    _t0 = time.time()
    if default_predicates is None:
        default_predicates = DEFAULT_PREDICATES
    ranked_predicates_default = default_predicates[:10]
    
    all_pairs = []
    n_images = len(input_data)
    
    for img_idx, img_data in enumerate(input_data):
        if verbose and n_images > 50 and (img_idx + 1) % 200 == 0:
            print(f"    [准备数据-全组合] 已处理 {img_idx + 1}/{n_images} 张图，当前 pair 数 {len(all_pairs)}，耗时 {time.time() - _t0:.1f}s")
        
        image_id = img_data['image_id']
        image_path = img_data['image_path']
        objects = img_data.get('objects', [])
        relations = img_data.get('relations', [])
        
        if len(objects) < 2:
            continue
        
        # 构建 (subject_id, object_id) -> [gt_predicates] 的映射
        gt_relations_map = {}
        for rel in relations:
            sid, oid, pred = rel.get('subject_id'), rel.get('object_id'), rel.get('predicate')
            if sid is not None and oid is not None and pred:
                key = (sid, oid)
                if key not in gt_relations_map:
                    gt_relations_map[key] = []
                gt_relations_map[key].append(pred)
        
        obj_dict = {obj['id']: obj for obj in objects}
        
        # 生成所有物体对组合 (subject_id != object_id)
        for i, subj_obj in enumerate(objects):
            for j, obj_obj in enumerate(objects):
                if i == j:
                    continue
                subject_id = subj_obj['id']
                object_id = obj_obj['id']
                subject_name = subj_obj['class_name']
                object_name = obj_obj['class_name']
                
                gt_predicates = gt_relations_map.get((subject_id, object_id), [])
                has_gt = len(gt_predicates) > 0
                
                all_pairs.append({
                    'image_id': image_id,
                    'image_path': image_path,
                    'subject_id': subject_id,
                    'object_id': object_id,
                    'subject': subject_name,
                    'object': object_name,
                    'subject_obj': subj_obj,
                    'object_obj': obj_obj,
                    'ranked_predicates': ranked_predicates_default,
                    'has_gt': has_gt,
                    'gt_predicates': gt_predicates
                })
    
    if verbose:
        print(f"    [准备数据-全组合] 全部完成，共 {len(all_pairs)} 个配对，总耗时 {time.time() - _t0:.1f}s")
    return all_pairs


def main():
    parser = argparse.ArgumentParser(description='第二阶段：生成详细relation描述（ThreadPoolExecutor优化版本）')
    parser.add_argument('--stage1_result', type=str, default=STAGE1_RESULT_FILE,
                       help='第一阶段结果文件路径（--all_combinations 模式下不需要）')
    parser.add_argument('--input_data', type=str, default=INPUT_DATA_FILE,
                       help='原始输入数据文件路径')
    parser.add_argument('--output', type=str, default=STAGE2_OUTPUT_FILE,
                       help='输出文件路径')
    parser.add_argument('--api_base_url', type=str, default=None,
                       help='API基础URL（可选，不指定则使用多实例负载均衡）')
    parser.add_argument('--api_key', type=str, default=API_KEY,
                       help='API密钥（默认使用dummy-key）')
    parser.add_argument('--api_model', type=str, default=API_MODEL_NAME,
                       help='API模型名称')
    parser.add_argument('--max_workers', type=int, default=108,
                       help='最大线程数，默认为24')
    parser.add_argument('--all_pairs', action='store_true',
                       help='推理一阶段输出的所有 pair（per_image_all_candidates）；默认仅推理 top100 中的 pair')
    parser.add_argument('--all_combinations', action='store_true',
                       help='从原始输入数据构建所有物体对组合进行推理（不依赖 stage1）；每张图生成 N*(N-1) 个配对')
    parser.add_argument(
        '--distance_filtered_pairs',
        action='store_true',
        help='pair 仅来自距离过滤 JSON（与 stage1 --filtered_pairs_file 一致），不读 stage1 结果中的 pair 列表；'
             'ranked_predicates 用默认 VG150 前 K 项（无 stage1 相似度）。与 --all_combinations 互斥',
    )
    parser.add_argument(
        '--filtered_pairs_file',
        type=str,
        default='/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/filtered_pairs_5000_v2_01.json',
        help='--distance_filtered_pairs 时：距离过滤结果 JSON（含 filtered_results）',
    )
    parser.add_argument(
        '--disable_distance_filter',
        action='store_true',
        help='与 --distance_filtered_pairs 联用：不做距离过滤，使用全 N*(N-1) pair（同 stage1 --disable_distance_filter）',
    )
    parser.add_argument(
        '--ranked_predicates_top',
        type=int,
        default=10,
        help='distance_filtered_pairs / all_combinations 时默认谓词列表取前 K 项',
    )

    # 先声明global，再使用这些变量
    global TOP_K_RELATIONS, MAX_NEW_TOKENS, TEMPERATURE, API_TIMEOUT, API_MAX_RETRIES
    
    parser.add_argument('--max_tokens', type=int, default=MAX_NEW_TOKENS,
                       help=f'最大生成token数，默认{MAX_NEW_TOKENS}')
    parser.add_argument('--temperature', type=float, default=TEMPERATURE,
                       help=f'温度参数，默认{TEMPERATURE}')
    parser.add_argument('--timeout', type=int, default=API_TIMEOUT,
                       help=f'API超时时间（秒），默认{API_TIMEOUT}')
    parser.add_argument('--max_retries', type=int, default=API_MAX_RETRIES,
                       help=f'最大重试次数，默认{API_MAX_RETRIES}')
    parser.add_argument('--top_k', type=int, default=TOP_K_RELATIONS,
                       help=f'每个配对选择的高置信度relation数量，默认{TOP_K_RELATIONS}')
    
    args = parser.parse_args()

    if args.distance_filtered_pairs and args.all_combinations:
        parser.error('--distance_filtered_pairs 与 --all_combinations 不能同时使用')
    if args.distance_filtered_pairs and args.all_pairs:
        parser.error('--distance_filtered_pairs 与 --all_pairs 不能同时使用（前者不读 stage1 pair）')
    if args.disable_distance_filter and not args.distance_filtered_pairs:
        parser.error('--disable_distance_filter 仅在与 --distance_filtered_pairs 联用时有效')

    # 更新全局变量
    TOP_K_RELATIONS = args.top_k
    MAX_NEW_TOKENS = args.max_tokens
    TEMPERATURE = args.temperature
    API_TIMEOUT = args.timeout
    API_MAX_RETRIES = args.max_retries
    
    # 从环境变量获取API配置（如果设置了）
    api_key = args.api_key or os.getenv("OPENAI_API_KEY", "dummy-key")
    
    # 解析API配置：支持单一URL或主机+端口列表
    if args.api_base_url and args.api_base_url != API_BASE_URL:
        # 如果用户明确提供了URL，使用单实例模式（向后兼容）
        import re
        url_match = re.match(r'http://([^:]+):(\d+)/v1', args.api_base_url)
        if url_match:
            api_host = url_match.group(1)
            api_ports = [int(url_match.group(2))]
            print(f"⚠️  使用单实例模式: {args.api_base_url}")
        else:
            api_host = API_HOST
            api_ports = API_PORTS
    else:
        # 默认使用多实例负载均衡配置
        api_host = API_HOST
        api_ports = API_PORTS
    
    print("="*80)
    print("第二阶段：生成 relation CoT 描述（ThreadPoolExecutor + 负载均衡）")
    print("="*80)
    if not args.all_combinations and not args.distance_filtered_pairs:
        print(f"✓ Stage1结果文件: {args.stage1_result}")
    elif args.distance_filtered_pairs:
        print("✓ 未使用 Stage1 结果中的 pair 列表（距离过滤或全组合模式）")
    print(f"✓ 输入数据文件: {args.input_data}")
    print(f"✓ 输出文件: {args.output}")
    print(f"✓ API主机: {api_host}")
    print(f"✓ API端口: {api_ports}")
    print(f"✓ API模型: {args.api_model}")
    print(f"✓ 最大线程数: {args.max_workers}")
    print(f"✓ Max Tokens: {args.max_tokens}")
    print(f"✓ Temperature: {args.temperature}")
    print(f"✓ Timeout: {args.timeout}")
    print(f"✓ Max Retries: {args.max_retries}")
    print(f"✓ Top-K Relations: {args.top_k}")
    if args.distance_filtered_pairs:
        infer_mode = (
            '全 N*(N-1)（--disable_distance_filter）'
            if args.disable_distance_filter
            else f'仅距离过滤 pair（{args.filtered_pairs_file}）'
        )
    else:
        infer_mode = '原始数据所有物体对组合' if args.all_combinations else (
            '一阶段输出的所有 pair' if args.all_pairs else '仅 top100 中的 pair'
        )
    print(f"✓ 推理范围: {infer_mode}")
    
    # 加载原始输入数据（all_combinations 和常规模式都需要）
    print(f"\n📖 正在加载原始输入数据...")
    with open(args.input_data, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
    
    if args.distance_filtered_pairs:
        # 与 predict_scene_graph_recall_stage1.py 的距离过滤后处理一致；实现见独立模块
        from generate_relation_stage2_api_thread_distance_pairs import (
            load_filtered_pairs_dict,
            prepare_data_distance_filtered_pairs,
        )

        print(f"\n📖 模式: 距离过滤 pair（不依赖 stage1 筛 pair）")
        if args.disable_distance_filter:
            print(f"📖 准备 pair（全组合，与 --all_combinations 一致）...")
            all_pairs = prepare_data_from_raw_all_combinations(
                input_data,
                default_predicates=DEFAULT_PREDICATES,
                verbose=True,
            )
            if args.ranked_predicates_top != 10:
                rp = DEFAULT_PREDICATES[: args.ranked_predicates_top]
                for p in all_pairs:
                    p['ranked_predicates'] = list(rp)
        else:
            print(f"📖 加载距离过滤: {args.filtered_pairs_file}")
            filtered_pairs_dict = load_filtered_pairs_dict(args.filtered_pairs_file)
            if not filtered_pairs_dict:
                print(
                    f"❌ 无法加载 filtered_pairs: {args.filtered_pairs_file}",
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
    elif args.all_combinations:
        # 全组合模式：直接从原始数据构建所有物体对，不依赖 stage1
        print(f"📖 正在准备推理数据（全组合模式，不依赖 stage1）...")
        all_pairs = prepare_data_from_raw_all_combinations(input_data, verbose=True)
        if args.ranked_predicates_top != 10:
            rp = DEFAULT_PREDICATES[: args.ranked_predicates_top]
            for p in all_pairs:
                p['ranked_predicates'] = list(rp)
    else:
        # 常规模式：需要 stage1 结果
        print(f"\n📖 正在加载第一阶段结果...")
        with open(args.stage1_result, 'r', encoding='utf-8') as f:
            stage1_data = json.load(f)
        
        # 创建image_id映射，支持字符串和整数类型的匹配
        image_data_map = {}
        for img in input_data:
            img_id = img['image_id']
            image_data_map[str(img_id)] = img
            if isinstance(img_id, int):
                image_data_map[img_id] = img
            elif isinstance(img_id, str) and img_id.isdigit():
                image_data_map[int(img_id)] = img
        
        # 准备推理数据（内部会打印进度）
        print(f"📖 正在准备推理数据...")
        all_pairs = prepare_data_for_inference(stage1_data, image_data_map, all_pairs_only=args.all_pairs, verbose=True)
    
    print(f"   共 {len(all_pairs)} 个配对需要处理")
    
    # 检查断点续传
    final_existing_results = load_existing_results(args.output)
    if final_existing_results:
        final_processed_pairs = get_processed_pairs(final_existing_results)
        print(f"✓ 发现最终合并结果: {len(final_processed_pairs)} 个配对")
        filtered_pairs = []
        for p in all_pairs:
            # 优先使用物体ID，如果没有则使用类别名（向后兼容）
            subject_id = p.get('subject_id', None)
            object_id = p.get('object_id', None)
            if subject_id is not None and object_id is not None:
                pair_key = (p['image_id'], subject_id, object_id)
            else:
                pair_key = (p['image_id'], p['subject'], p['object'])
            if pair_key not in final_processed_pairs:
                filtered_pairs.append(p)
        all_pairs = filtered_pairs
        print(f"✓ 过滤后剩余未处理配对: {len(all_pairs)} 个")
        if len(all_pairs) == 0:
            print("✓ 所有配对已处理完成")
            return
    
    # 使用 ThreadPoolExecutor 推理（支持负载均衡）
    print(f"\n[执行] 使用 ThreadPoolExecutor 推理（负载均衡）")
    print("-" * 80)
    
    inference_with_thread_pool(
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
        max_retries=args.max_retries
    )

    if args.distance_filtered_pairs:
        try:
            with open(args.output, 'r', encoding='utf-8') as f:
                out = json.load(f)
            if 'summary' not in out:
                out['summary'] = {}
            out['summary']['pair_source'] = (
                'all_nxn' if args.disable_distance_filter else 'distance_filtered_only'
            )
            out['summary']['filtered_pairs_file'] = (
                None if args.disable_distance_filter else args.filtered_pairs_file
            )
            out['summary']['ranked_predicates_top'] = args.ranked_predicates_top
            out['summary']['note'] = (
                '不依赖 stage1 embedding/no-relation 过滤后的 pair；pair 由距离过滤或全组合决定。'
            )
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(out, f, indent=2, ensure_ascii=False)
        except Exception:
            pass
    
    print(f"\n✓ 最终结果保存至: {args.output}")


if __name__ == "__main__":
    main()
