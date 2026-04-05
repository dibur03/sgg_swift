"""
第二阶段：基于输入文件中的pair，生成详细的relation描述（CoT风格）
输入：包含pair信息的JSON文件（test_2000_images_stage2_nocandidates_all.json）
输出：将生成的描述保存到新输出文件的stage2_generated_description字段

主要功能：
- 从输入文件读取所有pair
- 从原始数据文件获取bbox等原始信息
- 为每个pair调用模型生成描述
- 将结果保存到新的输出文件

通过调用部署了vllm服务的API进行推理（使用 ThreadPoolExecutor 优化）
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
import copy

try:
    from openai import OpenAI
except ImportError:
    print("请安装 openai 库: pip install openai")
    exit(1)

# ========== 配置 ==========
# 输入文件（包含pair信息）
INPUT_PAIRS_FILE = "/public/home/xiaojw2025/ms-swift/examples/infer/test_data/test_2000_images_stage2_nocandidates_all.json"

# 原始输入数据文件（用于获取图片路径和物体bbox信息）
INPUT_DATA_FILE = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json"

# 输出文件（结果将保存到此文件）
OUTPUT_FILE = "/public/home/xiaojw2025/ms-swift/examples/infer/test_data/test_2000_images_stage2_nocandidates_all_with_description_grpomaxhard550_sft2.json"

# API配置 - 多实例负载均衡
API_MODEL_NAME = "Qwen3-VL-4B-Instruct"
API_HOST = "ai_gpu34"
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
            'subject': pair_data.get('subject', ''),
            'object': pair_data.get('object', ''),
            'generated_description': stage2_results['generated_description']
        }
        
        return True, result
        
    except Exception as e:
        return False, str(e)


def inference_with_thread_pool(all_pairs, api_host, api_ports, api_key, api_model_name,
                               input_file_path, output_file_path, max_workers=24, max_tokens=MAX_NEW_TOKENS,
                               temperature=TEMPERATURE, timeout=API_TIMEOUT,
                               max_retries=API_MAX_RETRIES):
    """
    使用 ThreadPoolExecutor 执行推理（支持负载均衡），并将结果保存到输出文件
    
    Args:
        all_pairs: 所有配对数据
        api_host: API主机地址
        api_ports: API端口列表
        api_key: API密钥
        api_model_name: 模型名称
        input_file_path: 输入文件路径
        output_file_path: 输出文件路径（结果将保存到此文件）
        max_workers: 最大线程数
        其他参数: 生成参数
    """
    start_time = time.time()
    
    # 创建负载均衡器（线程安全，带客户端池）
    load_balancer = RoundRobinLoadBalancer(api_host, api_ports, api_key)
    print(f"✓ 创建负载均衡器: {len(api_ports)} 个API端点（复用客户端连接）")
    for port in api_ports:
        print(f"  - http://{api_host}:{port}/v1")
    
    # 加载输入文件（用于复制数据并更新结果）
    print(f"📖 正在加载输入文件...")
    with open(input_file_path, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
    
    # 复制输入数据到输出数据（深拷贝）
    output_data = copy.deepcopy(input_data)
    
    # 创建结果映射：image_id -> subject_id -> object_id -> result_index
    results_map = {}
    if 'results' in output_data:
        for idx, result in enumerate(output_data['results']):
            image_id = str(result['image_id'])
            subject_id = result.get('subject_id', None)
            object_id = result.get('object_id', None)
            if subject_id is not None and object_id is not None:
                key = (image_id, subject_id, object_id)
            else:
                key = (image_id, result.get('subject', ''), result.get('object', ''))
            results_map[key] = idx
    
    # 线程安全的计数器和锁
    processed_count = 0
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
            for pair_data in all_pairs
        }
        
        # 使用 tqdm 显示进度
        with tqdm(total=len(all_pairs), desc="处理配对", ncols=120) as pbar:
            for future in as_completed(future_to_pair):
                success, result_or_error = future.result()
                
                with results_lock:
                    if success:
                        # 更新输入文件中的对应结果
                        result = result_or_error
                        image_id = str(result['image_id'])
                        subject_id = result.get('subject_id', None)
                        object_id = result.get('object_id', None)
                        subject = result.get('subject', '')
                        object_name = result.get('object', '')
                        
                        # 尝试使用ID匹配
                        if subject_id is not None and object_id is not None:
                            key = (image_id, subject_id, object_id)
                        else:
                            # 如果缺少ID，使用名称匹配
                            key = (image_id, subject, object_name)
                        
                        if key in results_map:
                            result_idx = results_map[key]
                            output_data['results'][result_idx]['stage2_generated_description'] = result['generated_description']
                        
                        processed_count += 1
                        
                        # 定期保存
                        if processed_count % SAVE_INTERVAL == 0:
                            temp_output_path = output_file_path.replace('.json', '_temp.json')
                            with open(temp_output_path, 'w', encoding='utf-8') as f:
                                json.dump(output_data, f, indent=2, ensure_ascii=False)
                    else:
                        error_count += 1
                
                pbar.update(1)
                pbar.set_postfix({
                    'processed': processed_count,
                    'errors': error_count,
                    'time': f"{(time.time() - start_time)/60:.1f}min"
                })
    
    # 保存最终结果到输出文件
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    total_time = time.time() - start_time
    
    # 打印负载均衡统计
    lb_stats = load_balancer.get_stats()
    
    print(f"\n✅ 推理完成！")
    print(f"总配对数: {len(all_pairs)}")
    print(f"成功处理: {processed_count}")
    print(f"失败数: {error_count}")
    print(f"总耗时: {total_time/60:.2f}分钟")
    print(f"线程数: {max_workers}")
    print(f"\n📊 负载均衡统计:")
    for port, count in sorted(lb_stats.items()):
        percentage = (count / sum(lb_stats.values()) * 100) if sum(lb_stats.values()) > 0 else 0
        print(f"  端口 {port}: {count} 次请求 ({percentage:.1f}%)")


def prepare_data_for_inference(input_pairs_data, input_data_map, verbose=True):
    """
    准备推理数据：从输入文件读取pair，从原始数据文件获取bbox信息
    
    Args:
        input_pairs_data: 输入文件的数据（包含results列表）
        input_data_map: 原始输入数据 (image_id -> 图片信息)
        verbose: 是否打印进度
    """
    _t0 = time.time()
    all_pairs = []
    
    if 'results' not in input_pairs_data:
        print("错误：输入文件中没有找到 'results' 字段")
        return []
    
    results = input_pairs_data['results']
    n_results = len(results)
    
    if verbose:
        print(f"    [准备数据] 共 {n_results} 个pair，正在准备推理数据...")
    
    def _resolve_img(image_id):
        """解析图片信息，支持多种key类型"""
        img_id_str = str(image_id)
        if img_id_str in input_data_map:
            return input_data_map[img_id_str]
        if image_id in input_data_map:
            return input_data_map[image_id]
        if isinstance(image_id, str) and image_id.isdigit() and int(image_id) in input_data_map:
            return input_data_map[int(image_id)]
        return None
    
    processed = 0
    skipped_no_img = 0
    skipped_no_obj = 0
    
    for idx, pair_result in enumerate(results):
        if verbose and n_results > 50 and (idx + 1) % 200 == 0:
            print(f"    [准备数据] 已处理 {idx + 1}/{n_results} 个pair，耗时 {time.time() - _t0:.1f}s")
        
        image_id = pair_result['image_id']
        subject_id = pair_result.get('subject_id', None)
        object_id = pair_result.get('object_id', None)
        subject_name = pair_result.get('subject', '')
        object_name = pair_result.get('object', '')
        ranked_predicates = pair_result.get('ranked_predicates', [])
        
        # 从原始数据文件获取图片信息
        img_data = _resolve_img(image_id)
        if img_data is None:
            skipped_no_img += 1
            continue
        
        image_path = img_data['image_path']
        objects = img_data['objects']
        
        # 构建对象字典（按ID和名称）
        obj_dict_by_id = {obj['id']: obj for obj in objects}
        obj_dict_by_name = {obj['class_name']: obj for obj in objects}
        
        # 获取subject和object对象
        subject_obj = None
        object_obj = None
        
        if subject_id is not None and object_id is not None:
            if subject_id in obj_dict_by_id and object_id in obj_dict_by_id:
                subject_obj = obj_dict_by_id[subject_id]
                object_obj = obj_dict_by_id[object_id]
        else:
            if subject_name in obj_dict_by_name and object_name in obj_dict_by_name:
                subject_obj = obj_dict_by_name[subject_name]
                object_obj = obj_dict_by_name[object_name]
                # 更新ID
                subject_id = subject_obj.get('id', None)
                object_id = object_obj.get('id', None)
        
        if subject_obj is None or object_obj is None:
            skipped_no_obj += 1
            continue
        
        # 构建pair数据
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
            'has_gt': pair_result.get('has_gt', False),
            'gt_predicates': pair_result.get('gt_predicates', [])
        })
        processed += 1
    
    if verbose:
        print(f"    [准备数据] 全部完成，共 {len(all_pairs)} 个配对需要处理")
        print(f"    [准备数据] 跳过（图片不存在）: {skipped_no_img} 个")
        print(f"    [准备数据] 跳过（对象不存在）: {skipped_no_obj} 个")
        print(f"    [准备数据] 总耗时 {time.time() - _t0:.1f}s")
    
    return all_pairs


def main():
    parser = argparse.ArgumentParser(description='第二阶段：基于输入文件生成详细relation描述（ThreadPoolExecutor优化版本）')
    parser.add_argument('--input_pairs', type=str, default=INPUT_PAIRS_FILE,
                       help='输入pair文件路径')
    parser.add_argument('--input_data', type=str, default=INPUT_DATA_FILE,
                       help='原始输入数据文件路径（用于获取bbox信息）')
    parser.add_argument('--output', type=str, default=OUTPUT_FILE,
                       help='输出文件路径（结果将保存到此文件）')
    parser.add_argument('--api_base_url', type=str, default=None,
                       help='API基础URL（可选，不指定则使用多实例负载均衡）')
    parser.add_argument('--api_key', type=str, default=API_KEY,
                       help='API密钥（默认使用dummy-key）')
    parser.add_argument('--api_model', type=str, default=API_MODEL_NAME,
                       help='API模型名称')
    parser.add_argument('--max_workers', type=int, default=108,
                       help='最大线程数，默认为108')
    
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
    print("第二阶段：基于输入文件生成详细relation描述（ThreadPoolExecutor + 负载均衡）")
    print("="*80)
    print(f"✓ 输入pair文件: {args.input_pairs}")
    print(f"✓ 原始数据文件: {args.input_data}")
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
    
    # 加载输入pair文件
    print(f"\n📖 正在加载输入pair文件...")
    with open(args.input_pairs, 'r', encoding='utf-8') as f:
        input_pairs_data = json.load(f)
    
    # 加载原始输入数据
    print(f"📖 正在加载原始输入数据...")
    with open(args.input_data, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
    
    # 创建image_id映射，支持字符串和整数类型的匹配
    image_data_map = {}
    for img in input_data:
        img_id = img['image_id']
        # 同时支持字符串和整数类型的key
        image_data_map[str(img_id)] = img
        if isinstance(img_id, int):
            image_data_map[img_id] = img
        elif isinstance(img_id, str) and img_id.isdigit():
            image_data_map[int(img_id)] = img
    
    # 准备推理数据
    print(f"📖 正在准备推理数据...")
    all_pairs = prepare_data_for_inference(input_pairs_data, image_data_map, verbose=True)
    print(f"   共 {len(all_pairs)} 个配对需要处理")
    
    if len(all_pairs) == 0:
        print("✓ 所有配对已处理完成或没有需要处理的配对")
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
        args.input_pairs,  # 输入文件路径
        args.output,  # 输出文件路径
        max_workers=args.max_workers,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        timeout=args.timeout,
        max_retries=args.max_retries
    )
    
    print(f"\n✓ 最终结果已保存至: {args.output}")


if __name__ == "__main__":
    main()

