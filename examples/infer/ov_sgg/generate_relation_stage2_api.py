"""
第二阶段：基于第一阶段的高置信度relation结果，生成详细的relation描述（CoT风格）
输入：第一阶段的结果文件（predict_scene_graph_recall.py的输出）
输出：包含生成描述的完整结果

主要功能：
- 为每张图片的每个pair调用一次prompt
- prompt中包含该pair的候选谓词的相对排名（最多10个，按相似度排序）
- 基于相对排名，生成尽可能长的CoT风格的关系描述和总结

通过调用部署了vllm服务的API进行推理
"""

import json
from PIL import Image
from tqdm import tqdm
import os
import sys
import warnings
import argparse
import multiprocessing as mp
from multiprocessing import Manager
import math
import time
import traceback
import base64
import threading

try:
    from openai import OpenAI
except ImportError:
    print("请安装 openai 库: pip install openai")
    exit(1)

# ========== 配置 ==========
# 第一阶段结果文件（输入）
STAGE1_RESULT_FILE = "/public/home/xiaojw2025/Data/embedding_similarity/vlm2vec_qwen2vl/result_recall_2000_filter_01/result_recall_2000_filter_01.json"

# 原始输入数据文件（用于获取图片路径和物体bbox信息）
INPUT_DATA_FILE = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json"

# 第二阶段输出文件
STAGE2_OUTPUT_FILE = "/public/home/xiaojw2025/Data/stage2/grpo_trained/2000_all.json"

# API配置 - 多实例负载均衡
API_MODEL_NAME = "Qwen3-VL-4B-Instruct"
API_HOST = "ai_gpu35"
API_PORTS = [8001, 8002, 8003, 8004]  # 4个独立实例的端口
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
    线程安全的轮询负载均衡器（适用于多进程环境）
    用于在多个 vLLM 实例之间分发请求
    注意：每个进程会有自己的负载均衡器实例
    """
    def __init__(self, host, ports):
        """
        初始化负载均衡器
        
        Args:
            host: API 主机地址
            ports: 端口列表
        """
        self.host = host
        self.ports = ports
        self.current = 0
        self.lock = threading.Lock()
        self.request_count = {port: 0 for port in ports}  # 跟踪每个端口的请求数
    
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
    
    # 构建prompt（全英文，CoT风格）
    # prompt_text = (
    #     # --- 1. 数据输入部分 (保持原样，利用 Qwen-VL 的定位能力) ---
    #     f"In this image, there are two objects:\n"
    #     f"- <|object_ref_start|>{subject_obj['class_name']}<|object_ref_end|> at <|box_start|>({subject_bbox_str})<|box_end|>\n"
    #     f"- <|object_ref_start|>{object_obj['class_name']}<|object_ref_end|> at <|box_start|>({object_bbox_str})<|box_end|>\n\n"
    #     f"Stage 1 predicted candidate predicates for this pair (ranked by similarity, top candidates):\n{predicates_text_str}\n\n"

    #     # --- 2. 指令部分 (强制结构化输出) ---
    #     f"Based on the ranking information and the image, please analyze the relationship.\n"
    #     f"IMPORTANT: You must strictly follow the format below using the specific headers enclosed in brackets. Do not output any conversational filler.\n\n"

    #     # --- 结构段落 1: 视觉证据 ---
    #     f"<VISUAL_EVIDENCE>\n"
    #     f"Describe the spatial layout  and visual details.</VISUAL_EVIDENCE>\n"

    #     # --- 结构段落 2: 候选谓词验证 ---
    #     f"<CANDIDATE_VERIFICATION>\n"
    #     f"Evaluate the top candidates listed above. Which ones are supported by visual evidence? Which ones should be rejected and why?</CANDIDATE_VERIFICATION>\n"

    #     # --- 结构段落 3: 推理思考 ---
    #     f"<REASONING_THINKING>\n"
    #     f"Provide step-by-step logical reasoning. Connect the visual evidence to the most likely relationship. Explain the interaction mechanism.</REASONING_THINKING>\n"

    #     # --- 结构段落 4: 总结结论 ---
    #     f"<FINAL_SUMMARY>\n"
    #     f"State the final relationship predicate and a brief summary sentence describing the interaction.</FINAL_SUMMARY>"
    # )
    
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
                                   max_retries=API_MAX_RETRIES,
                                   api_key=API_KEY):
    """
    为一个配对生成CoT风格的详细描述（使用API调用，支持负载均衡和故障转移）
    
    Args:
        load_balancer: RoundRobinLoadBalancer实例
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
        api_key: API密钥
    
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
            # 为每个URL创建独立的客户端
            client = OpenAI(api_key=api_key, base_url=base_url)
            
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
        print(f"生成失败: {str(e)}")
        traceback.print_exc()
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


def split_data(data, num_splits):
    """将数据均衡分割成num_splits份"""
    if num_splits <= 1:
        return [data]
    
    total = len(data)
    if total == 0:
        # 如果数据为空，返回num_splits个空列表
        return [[] for _ in range(num_splits)]
    
    chunk_size = math.ceil(total / num_splits)
    chunks = []
    
    for i in range(num_splits):
        start = i * chunk_size
        end = min(start + chunk_size, total)
        if start < total:
            chunks.append(data[start:end])
        else:
            # 确保总是返回num_splits个chunks，即使有些是空的
            chunks.append([])
    
    return chunks


def inference_with_api(worker_id, data_chunk, api_host, api_ports, api_key, api_model_name,
                      output_prefix, shared_stats, max_tokens=MAX_NEW_TOKENS,
                      temperature=TEMPERATURE, timeout=API_TIMEOUT,
                      max_retries=API_MAX_RETRIES, position=None, total_workers=1):
    """使用API执行推理（支持负载均衡）"""
    start_time = time.time()
    
    # 使用文件输出避免多进程打印混乱
    log_prefix = f"[Worker {worker_id}]"
    
    try:
        # 创建负载均衡器（每个进程有自己的实例）
        load_balancer = RoundRobinLoadBalancer(api_host, api_ports)
        
        # 检查断点续传
        worker_output_path = f"{output_prefix}_worker{worker_id}.json"
        
        existing_results = load_existing_results(worker_output_path)
        processed_pairs = get_processed_pairs(existing_results)
        
        # 过滤未处理的配对（使用物体ID区分同名物体）
        unprocessed_chunk = []
        for pair_data in data_chunk:
            # 优先使用物体ID，如果没有则使用类别名（向后兼容）
            subject_id = pair_data.get('subject_id', None)
            object_id = pair_data.get('object_id', None)
            if subject_id is not None and object_id is not None:
                pair_key = (pair_data['image_id'], subject_id, object_id)
            else:
                pair_key = (pair_data['image_id'], pair_data['subject'], pair_data['object'])
            if pair_key not in processed_pairs:
                unprocessed_chunk.append(pair_data)
        
        if not unprocessed_chunk:
            shared_stats[str(worker_id)] = {
                'processed': len(processed_pairs),
                'total': len(data_chunk),
                'errors': 0,
                'time_minutes': 0,
                'status': 'completed'
            }
            return
        
        # 加载已存在的结果
        all_results = existing_results.get('results', []) if existing_results else []
        processed_count = len(processed_pairs)
        error_count = 0
        total_count = len(unprocessed_chunk)
        
        # 初始化统计信息
        shared_stats[str(worker_id)] = {
            'processed': processed_count,
            'total': total_count,
            'errors': 0,
            'time_minutes': 0,
            'status': 'running'
        }
        
        # 处理未处理的配对，每个worker使用独立的进度条
        # 注意：在多进程环境中，每个进程的tqdm是独立的，position参数可能不生效
        pbar = tqdm(
            unprocessed_chunk, 
            desc=f"Worker {worker_id:2d}",
            leave=True,
            ncols=120,
            unit="pair",
            mininterval=1.0,  # 最小更新间隔，减少刷新频率
            maxinterval=5.0   # 最大更新间隔
        )
        
        for pair_data in pbar:
            try:
                image_path = pair_data['image_path']
                if not os.path.exists(image_path):
                    continue
                
                with Image.open(image_path) as img:
                    original_width, original_height = img.size
                
                # 生成CoT风格的详细描述（使用API，支持负载均衡和故障转移）
                stage2_results = generate_relation_for_pair_api(
                    load_balancer, image_path, pair_data,
                    original_width, original_height,
                    model_name=api_model_name,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=timeout,
                    max_retries=max_retries,
                    api_key=api_key
                )
                
                # 保存结果（包含物体ID以区分同名物体）
                result = {
                    'image_id': pair_data['image_id'],
                    'subject_id': pair_data.get('subject_id', None),  # 添加subject_id
                    'object_id': pair_data.get('object_id', None),  # 添加object_id
                    'subject': pair_data['subject'],
                    'object': pair_data['object'],
                    'ranked_predicates': pair_data['ranked_predicates'],
                    'stage2_generated_description': stage2_results['generated_description'],
                    'has_gt': pair_data.get('has_gt', False),
                    'gt_predicates': pair_data.get('gt_predicates', [])
                }
                
                all_results.append(result)
                processed_count += 1
                
                # 更新统计信息（实时更新）
                shared_stats[str(worker_id)] = {
                    'processed': processed_count,
                    'total': total_count,
                    'errors': error_count,
                    'time_minutes': (time.time() - start_time) / 60,
                    'status': 'running'
                }
                
                # 定期保存
                if processed_count % SAVE_INTERVAL == 0:
                    output_data = {
                        'summary': {
                            'total_pairs': len(all_results),
                            'processed_pairs': processed_count
                        },
                        'results': all_results
                    }
                    temp_output_path = f"{output_prefix}_worker{worker_id}_temp.json"
                    with open(temp_output_path, 'w', encoding='utf-8') as f:
                        json.dump(output_data, f, indent=2, ensure_ascii=False)
            
            except Exception as e:
                error_count += 1
                shared_stats[str(worker_id)] = {
                    'processed': processed_count,
                    'total': total_count,
                    'errors': error_count,
                    'time_minutes': (time.time() - start_time) / 60,
                    'status': 'running',
                    'last_error': str(e)[:100]
                }
        
        pbar.close()
        
        # 保存最终结果
        output_data = {
            'summary': {
                'total_pairs': len(all_results),
                'processed_pairs': processed_count,
                'error_count': error_count
            },
            'results': all_results
        }
        
        with open(worker_output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        # 更新最终统计信息
        shared_stats[str(worker_id)] = {
            'processed': processed_count,
            'total': total_count,
            'errors': error_count,
            'time_minutes': (time.time() - start_time) / 60,
            'status': 'completed'
        }
    
    except Exception as e:
        shared_stats[str(worker_id)] = {
            'processed': 0,
            'total': len(data_chunk),
            'errors': len(data_chunk),
            'time_minutes': (time.time() - start_time) / 60,
            'status': 'failed',
            'error_msg': str(e)
        }


def monitor_progress(shared_stats, num_workers, stop_event, update_interval=3):
    """
    在主进程中监控所有worker的进度，定期打印汇总信息
    
    Args:
        shared_stats: 共享的统计信息字典
        num_workers: worker数量
        stop_event: 停止事件
        update_interval: 更新间隔（秒）
    """
    last_update_time = 0
    
    while not stop_event.is_set():
        time.sleep(update_interval)
        
        # 收集所有worker的统计信息
        total_processed = 0
        total_errors = 0
        total_items = 0
        active_workers = 0
        worker_details = []
        
        for worker_id in range(num_workers):
            stats = shared_stats.get(str(worker_id), {})
            processed = stats.get('processed', 0)
            total = stats.get('total', 0)
            errors = stats.get('errors', 0)
            time_min = stats.get('time_minutes', 0)
            status = stats.get('status', 'unknown')
            
            total_processed += processed
            total_errors += errors
            total_items += total
            if status == 'running':
                active_workers += 1
            
            if total > 0:
                progress_pct = (processed / total) * 100
                worker_details.append({
                    'id': worker_id,
                    'processed': processed,
                    'total': total,
                    'progress': progress_pct,
                    'errors': errors,
                    'time': time_min,
                    'status': status
                })
        
        # 打印汇总信息（使用print，让tqdm自动处理位置）
        print("\n" + "=" * 100)
        print(f"📊 实时进度汇总 (更新时间: {time.strftime('%H:%M:%S')})")
        print("=" * 100)
        
        # 按进度排序显示worker详情
        worker_details.sort(key=lambda x: x['id'])
        for detail in worker_details:
            status_icon = {
                'running': '🔄',
                'completed': '✅',
                'failed': '❌',
                'unknown': '⏸️'
            }.get(detail['status'], '❓')
            
            progress_bar_length = 30
            filled = int(progress_bar_length * detail['progress'] / 100)
            bar = '█' * filled + '░' * (progress_bar_length - filled)
            
            print(
                f"  Worker {detail['id']:2d} {status_icon} | {bar} | "
                f"{detail['processed']:5d}/{detail['total']:5d} ({detail['progress']:5.1f}%) | "
                f"错误: {detail['errors']:3d} | 耗时: {detail['time']:6.2f}分钟"
            )
        
        # 显示总计
        print("-" * 100)
        if total_items > 0:
            overall_progress = (total_processed / total_items) * 100
            print(
                f"  📈 总计: {total_processed:6d}/{total_items:6d} ({overall_progress:5.1f}%) | "
                f"错误: {total_errors:4d} | 活跃Worker: {active_workers:2d}/{num_workers:2d}"
            )
        print("=" * 100 + "\n")


def merge_results(output_prefix, num_workers, final_output_path, total_pairs):
    """合并所有worker的结果"""
    print(f"\n合并 {num_workers} 个worker的结果...")
    
    all_results = []
    processed_pairs = set()
    
    for worker_id in range(num_workers):
        worker_output_path = f"{output_prefix}_worker{worker_id}.json"
        if os.path.exists(worker_output_path):
            with open(worker_output_path, 'r', encoding='utf-8') as f:
                worker_results = json.load(f)
                for result in worker_results.get('results', []):
                    # 优先使用物体ID，如果没有则使用类别名（向后兼容）
                    subject_id = result.get('subject_id', None)
                    object_id = result.get('object_id', None)
                    if subject_id is not None and object_id is not None:
                        pair_key = (result['image_id'], subject_id, object_id)
                    else:
                        pair_key = (result['image_id'], result['subject'], result['object'])
                    if pair_key not in processed_pairs:
                        all_results.append(result)
                        processed_pairs.add(pair_key)
    
    # 保存合并结果
    output_data = {
        'summary': {
            'total_pairs': len(all_results),
            'total_images': len(set(r['image_id'] for r in all_results)),
            'top_k_relations': TOP_K_RELATIONS,
            'generation_max_tokens': MAX_NEW_TOKENS,
            'generation_temperature': TEMPERATURE,
            'num_workers': num_workers
        },
        'results': all_results
    }
    
    os.makedirs(os.path.dirname(final_output_path), exist_ok=True)
    with open(final_output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"✓ 合并完成，共 {len(all_results)} 个配对")


def prepare_data_for_inference(stage1_data, input_data_map, all_pairs_only=False):
    """
    准备推理数据。
    
    Args:
        stage1_data: 第一阶段结果
        input_data_map: 原始输入数据 (image_id -> 图片信息)
        all_pairs_only: 若为 True，推理全部 pair（每张图内所有物体两两配对）；
                        若为 False，仅推理 top100 中出现过的 pair（原逻辑）
    """
    per_image_top100 = stage1_data.get('per_image_top100_candidates', {})
    
    def _resolve_img(image_id):
        if image_id in input_data_map:
            return input_data_map[image_id]
        if str(image_id) in input_data_map:
            return input_data_map[str(image_id)]
        if isinstance(image_id, str) and image_id.isdigit() and int(image_id) in input_data_map:
            return input_data_map[int(image_id)]
        return None
    
    def _build_top100_lookup():
        """从 stage1 top100 构建 (image_id, subject_id, object_id) -> {ranked_predicates, has_gt, gt_predicates} 的查找表"""
        lookup = {}
        for image_id, top100_candidates in per_image_top100.items():
            pair_candidates = {}
            for candidate in top100_candidates:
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
                pair_candidates[pair_key]['has_gt'] = candidate.get('has_gt', False)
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
    
    top100_lookup = _build_top100_lookup()
    all_pairs = []
    
    if all_pairs_only:
        # 推理全部 pair：遍历 input_data 中所有图片，生成每张图内所有物体两两有序对
        seen_image_ids = set()
        for img_data in input_data_map.values():
            image_id = img_data['image_id']
            dedup_key = str(image_id)  # 同一张图可能对应多类 key，用 str 去重
            if dedup_key in seen_image_ids:
                continue
            seen_image_ids.add(dedup_key)
            image_path = img_data['image_path']
            objects = img_data['objects']
            if not os.path.exists(image_path):
                continue
            n = len(objects)
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    sub_obj = objects[i]
                    obj_obj = objects[j]
                    subject_id = sub_obj['id']
                    object_id = obj_obj['id']
                    lookup_key = (str(image_id), subject_id, object_id)
                    info = top100_lookup.get(lookup_key, {'ranked_predicates': [], 'has_gt': False, 'gt_predicates': []})
                    all_pairs.append({
                        'image_id': image_id,
                        'image_path': image_path,
                        'subject_id': subject_id,
                        'object_id': object_id,
                        'subject': sub_obj['class_name'],
                        'object': obj_obj['class_name'],
                        'subject_obj': sub_obj,
                        'object_obj': obj_obj,
                        'ranked_predicates': info['ranked_predicates'],
                        'has_gt': info['has_gt'],
                        'gt_predicates': info['gt_predicates']
                    })
        return all_pairs
    
    # 原逻辑：仅推理 top100 中出现过的 pair
    for image_id, top100_candidates in per_image_top100.items():
        img_data = _resolve_img(image_id)
        if img_data is None:
            continue
        image_path = img_data['image_path']
        objects = img_data['objects']
        if not os.path.exists(image_path):
            continue
        obj_dict_by_name = {obj['class_name']: obj for obj in objects}
        obj_dict_by_id = {obj['id']: obj for obj in objects}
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
            if not candidates:
                continue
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
            ranked_predicates = [item['predicate'] for item in top_predicates]
            has_gt = False
            gt_predicates = []
            for candidate in top100_candidates:
                match = False
                if subject_id is not None and object_id is not None:
                    match = (candidate.get('subject_id') == subject_id and candidate.get('object_id') == object_id)
                else:
                    match = (candidate['subject'] == subject_name and candidate['object'] == object_name)
                if match:
                    has_gt = candidate.get('has_gt', False)
                    gt_predicates = candidate.get('gt_predicates', [])
                    break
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
    
    return all_pairs


def main():
    parser = argparse.ArgumentParser(description='第二阶段：生成详细relation描述（API版本）')
    parser.add_argument('--stage1_result', type=str, default=STAGE1_RESULT_FILE,
                       help='第一阶段结果文件路径')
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
    parser.add_argument('--num_workers', type=int, default=24,
                       help='工作进程数，默认为4')
    parser.add_argument('--all_pairs', action='store_true',
                       help='推理全部 pair（每张图内所有物体两两配对）；默认仅推理 top100 中出现过的 pair')
    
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
    print("第二阶段：基于第一阶段结果生成详细relation描述（API + 负载均衡）")
    print("="*80)
    print(f"✓ Stage1结果文件: {args.stage1_result}")
    print(f"✓ 输入数据文件: {args.input_data}")
    print(f"✓ 输出文件: {args.output}")
    print(f"✓ API主机: {api_host}")
    print(f"✓ API端口: {api_ports}")
    print(f"✓ API模型: {args.api_model}")
    print(f"✓ 工作进程数: {args.num_workers}")
    print(f"✓ Max Tokens: {args.max_tokens}")
    print(f"✓ Temperature: {args.temperature}")
    print(f"✓ Timeout: {args.timeout}")
    print(f"✓ Max Retries: {args.max_retries}")
    print(f"✓ Top-K Relations: {args.top_k}")
    print(f"✓ 推理范围: {'全部 pair' if args.all_pairs else '仅 top100 中的 pair'}")
    
    # 加载第一阶段结果
    print(f"\n📖 正在加载第一阶段结果...")
    with open(args.stage1_result, 'r', encoding='utf-8') as f:
        stage1_data = json.load(f)
    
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
    all_pairs = prepare_data_for_inference(stage1_data, image_data_map, all_pairs_only=args.all_pairs)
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
    
    if args.num_workers == 1:
        # 单进程模式
        print(f"\n[3/3] 单进程API推理模式（负载均衡）")
        print("-" * 80)
        
        # 创建负载均衡器
        load_balancer = RoundRobinLoadBalancer(api_host, api_ports)
        print(f"✓ 创建负载均衡器: {len(api_ports)} 个API端点")
        for port in api_ports:
            print(f"  - http://{api_host}:{port}/v1")
        
        # 检查断点续传
        existing_results = load_existing_results(args.output)
        processed_pairs = get_processed_pairs(existing_results)
        
        if processed_pairs:
            print(f"✓ 发现已处理结果: {len(processed_pairs)} 个配对")
        
        unprocessed_pairs = []
        for p in all_pairs:
            # 优先使用物体ID，如果没有则使用类别名（向后兼容）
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
        
        all_results = existing_results.get('results', []) if existing_results else []
        processed_count = len(processed_pairs)
        
        for pair_data in tqdm(unprocessed_pairs, desc="处理配对"):
            try:
                image_path = pair_data['image_path']
                with Image.open(image_path) as img:
                    original_width, original_height = img.size
                
                # 生成CoT风格的详细描述（使用API，支持负载均衡和故障转移）
                stage2_results = generate_relation_for_pair_api(
                    load_balancer, image_path, pair_data,
                    original_width, original_height,
                    model_name=args.api_model,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                    api_key=api_key
                )
                
                result = {
                    'image_id': pair_data['image_id'],
                    'subject_id': pair_data.get('subject_id', None),  # 添加subject_id
                    'object_id': pair_data.get('object_id', None),  # 添加object_id
                    'subject': pair_data['subject'],
                    'object': pair_data['object'],
                    'ranked_predicates': pair_data['ranked_predicates'],
                    'stage2_generated_description': stage2_results['generated_description'],
                    'has_gt': pair_data.get('has_gt', False),
                    'gt_predicates': pair_data.get('gt_predicates', [])
                }
                
                all_results.append(result)
                processed_count += 1
                
                if processed_count % SAVE_INTERVAL == 0:
                    output_data = {
                        'summary': {
                            'total_pairs': len(all_results),
                            'processed_pairs': processed_count
                        },
                        'results': all_results
                    }
                    with open(args.output, 'w', encoding='utf-8') as f:
                        json.dump(output_data, f, indent=2, ensure_ascii=False)
            
            except Exception as e:
                print(f"处理配对出错: {str(e)}")
        
        # 保存最终结果
        output_data = {
            'summary': {
                'total_pairs': len(all_results),
                'top_k_relations': TOP_K_RELATIONS,
                'generation_max_tokens': MAX_NEW_TOKENS,
                'generation_temperature': TEMPERATURE
            },
            'results': all_results
        }
        
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ 推理完成！处理了 {processed_count} 个配对")
    
    else:
        # 多进程模式
        print(f"\n[3/3] 多进程API推理模式 ({args.num_workers} 个worker)")
        print("-" * 80)
        
        output_prefix = args.output.replace('.json', '')
        
        # 分割数据
        data_chunks = split_data(all_pairs, args.num_workers)
        
        # 确保data_chunks的长度等于num_workers
        if len(data_chunks) < args.num_workers:
            while len(data_chunks) < args.num_workers:
                data_chunks.append([])
        
        print(f"✓ 数据已分割成 {len(data_chunks)} 份")
        print(f"✓ 启动 {args.num_workers} 个worker进程...")
        print("\n" + "=" * 100)
        print("提示: 每个Worker的进度条会显示在下方，主进程会实时显示汇总进度")
        print("=" * 100 + "\n")
        time.sleep(1)  # 给用户时间看到提示
        
        # 使用multiprocessing启动多个进程
        manager = Manager()
        shared_stats = manager.dict()
        
        processes = []
        start_time = time.time()
        
        # 启动进度监控线程
        stop_monitor = threading.Event()
        monitor_thread = threading.Thread(
            target=monitor_progress,
            args=(shared_stats, args.num_workers, stop_monitor),
            daemon=True
        )
        monitor_thread.start()
        
        # 启动worker进程
        for worker_id, chunk in enumerate(data_chunks):
            if len(chunk) == 0:
                # 即使chunk为空，也初始化统计信息
                shared_stats[str(worker_id)] = {
                    'processed': 0,
                    'total': 0,
                    'errors': 0,
                    'time_minutes': 0,
                    'status': 'completed'
                }
                continue
            p = mp.Process(
                target=inference_with_api,
                args=(worker_id, chunk, api_host, api_ports, api_key, args.api_model,
                     output_prefix, shared_stats, args.max_tokens,
                     args.temperature, args.timeout, args.max_retries,
                     worker_id, args.num_workers)  # 传递position和total_workers
            )
            p.start()
            processes.append(p)
        
        # 等待所有进程完成
        for p in processes:
            p.join()
        
        # 停止监控线程
        stop_monitor.set()
        monitor_thread.join(timeout=1)
        
        # 显示最终进度
        print("\n" + "=" * 100)
        print("所有worker推理完成，开始合并结果...")
        print("=" * 100)
        
        # 合并结果
        merge_results(output_prefix, args.num_workers, args.output, len(all_pairs))
        
        # 输出最终统计
        total_time = time.time() - start_time
        total_processed = sum(stats.get("processed", 0) for stats in shared_stats.values())
        total_errors = sum(stats.get("errors", 0) for stats in shared_stats.values())
        
        print("\n" + "=" * 100)
        print("多进程API推理完成！")
        print("=" * 100)
        print(f"总配对数: {len(all_pairs)}")
        print(f"成功处理: {total_processed}")
        print(f"失败数: {total_errors}")
        print(f"总耗时: {total_time/60:.2f}分钟")
        print(f"总进程数: {args.num_workers}")
        print("=" * 100)
        print(f"✓ 最终结果保存至: {args.output}")


if __name__ == "__main__":
    # 在Linux上，必须使用spawn方法才能在多进程中正确使用
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()

