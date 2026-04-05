"""
SGCLS 三阶段完整流程脚本

此脚本串联完整的 SGCLS 场景图预测与评估流程：

Stage 0: 物体分类 (predict_object_class_recall.py)
    - 输入: VG150 测试数据（GT bbox）
    - 输出: 每个物体的 Top-3 预测类别

Stage 1: 关系预测 SGCLS 适配 (stage1_sgcls_adapter.py)
    - 输入: GT bbox + 预测的物体类别
    - 输出: 每个 pair 的 50 个谓词分数

Stage 2: CoT 生成 (generate_relation_stage2_api_thread.py)
    - 输入: Stage1 的 top100 pair
    - 输出: CoT 风格的关系描述

Stage 3: 关系重排序 (predict_scene_graph_recall_stage3.py)
    - 输入: CoT 描述
    - 输出: 最终关系分数

Stage 4: 场景图评估 (sgcls_evaluator.py)
    - 输入: 物体分类结果 + 关系预测结果
    - 输出: Recall@100 / Mean Recall@100

使用方法:
    python run_sgcls_pipeline.py --input_file /path/to/test_data.json --output_dir /path/to/output
"""

import os
import sys
import subprocess
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional
import time


# ==================== 默认路径配置 ====================
# 数据目录
DATASET_DIR = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150"
OUTPUT_BASE_DIR = "/public/home/xiaojw2025/Data/sgcls_results"

DEFAULT_CONFIG = {
    'input_file': f'{DATASET_DIR}/test_2000_images.json',
    'output_dir': OUTPUT_BASE_DIR,
    'model_path': '/public/home/xiaojw2025/.cache/modelscope/hub/models/Qwen/Qwen3-VL-Embedding-2B',
    'stage2_api_host': 'hexm03',
    'stage2_api_ports': [8891, 8892, 8893, 8894],
    'stage2_api_model': 'Qwen3-VL-4B-Instruct',
}

# 脚本路径（相对于当前文件）
SCRIPT_DIR = Path(__file__).parent
STAGE0_SCRIPT = SCRIPT_DIR / 'predict_object_class_recall.py'
STAGE1_SCRIPT = SCRIPT_DIR / 'stage1_sgcls_adapter.py'
STAGE2_SCRIPT = SCRIPT_DIR / 'generate_relation_stage2_api_thread.py'
STAGE3_SCRIPT = SCRIPT_DIR / 'predict_scene_graph_recall_stage3.py'
STAGE4_SCRIPT = SCRIPT_DIR / 'sgcls_evaluator.py'


# ==================== 辅助函数 ====================

def run_command(cmd: List[str], description: str, env: Optional[Dict] = None) -> bool:
    """
    运行命令并打印输出
    
    Args:
        cmd: 命令列表
        description: 命令描述
        env: 环境变量字典
    
    Returns:
        是否成功
    """
    print(f"\n{'='*80}")
    print(f"执行: {description}")
    print(f"命令: {' '.join(cmd)}")
    print(f"{'='*80}\n")
    
    start_time = time.time()
    
    # 合并环境变量
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    
    try:
        result = subprocess.run(
            cmd,
            env=run_env,
            check=True,
            capture_output=False,  # 实时输出到控制台
            text=True
        )
        elapsed = time.time() - start_time
        print(f"\n✅ {description} 完成 (耗时: {elapsed:.1f}s)")
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"\n❌ {description} 失败 (耗时: {elapsed:.1f}s)")
        print(f"   错误码: {e.returncode}")
        return False


def check_file_exists(filepath: str, description: str) -> bool:
    """检查文件是否存在"""
    if os.path.exists(filepath):
        print(f"   ✓ {description}: {filepath}")
        return True
    else:
        print(f"   ✗ {description} 不存在: {filepath}")
        return False


def load_json_summary(filepath: str) -> Optional[Dict]:
    """加载 JSON 文件的 summary 部分"""
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        return data.get('summary', {})
    except Exception as e:
        print(f"   ⚠️  无法加载 {filepath}: {e}")
        return None


# ==================== 阶段执行函数 ====================

def run_stage0_object_classification(args) -> Optional[str]:
    """
    Stage 0: 物体分类
    
    Returns:
        输出文件路径，失败返回 None
    """
    print("\n" + "="*80)
    print("Stage 0: 物体分类")
    print("="*80)
    
    output_file = os.path.join(args.output_dir, 'stage0_object_class_results.json')
    
    cmd = [
        'python', str(STAGE0_SCRIPT),
        '--input_file', args.input_file,
        '--output_file', output_file,
        '--model_path', args.model_path,
        '--num_gpus', str(args.num_gpus),
    ]
    
    if run_command(cmd, "Stage 0: 物体分类"):
        return output_file
    return None


def run_stage1_relation_prediction(args, stage0_output: str) -> Optional[str]:
    """
    Stage 1: 关系预测 SGCLS 适配
    
    Returns:
        输出文件路径，失败返回 None
    """
    print("\n" + "="*80)
    print("Stage 1: 关系预测 SGCLS 适配")
    print("="*80)
    
    output_file = os.path.join(args.output_dir, 'stage1_sgcls_relation_results.json')
    
    cmd = [
        'python', str(STAGE1_SCRIPT),
        '--input_file', args.input_file,
        '--obj_result_file', stage0_output,
        '--output_file', output_file,
        '--model_path', args.model_path,
        '--num_gpus', str(args.num_gpus),
        '--obj_top_k', str(args.obj_topk),
    ]
    
    if run_command(cmd, "Stage 1: 关系预测 SGCLS 适配"):
        return output_file
    return None


def run_stage2_cot_generation(args, stage1_output: str) -> Optional[str]:
    """
    Stage 2: CoT 生成
    
    Returns:
        输出文件路径，失败返回 None
    """
    print("\n" + "="*80)
    print("Stage 2: CoT 生成")
    print("="*80)
    
    output_file = os.path.join(args.output_dir, 'stage2_cot_results.json')
    
    # 构建 API 配置
    api_ports_str = ','.join(map(str, args.stage2_api_ports))
    
    cmd = [
        'python', str(STAGE2_SCRIPT),
        '--stage1_result', stage1_output,
        '--input_data', args.input_file,
        '--output', output_file,
        '--api_host', args.stage2_api_host,
        '--api_ports', api_ports_str,
        '--api_model', args.stage2_api_model,
        '--max_workers', str(args.stage2_max_workers),
        '--max_tokens', str(args.stage2_max_tokens),
        '--temperature', str(args.stage2_temperature),
    ]
    
    # 设置 API 环境变量
    env = {
        'API_HOST': args.stage2_api_host,
        'API_PORTS': api_ports_str,
    }
    
    if run_command(cmd, "Stage 2: CoT 生成", env=env):
        return output_file
    return None


def run_stage3_relation_reranking(args, stage2_output: str) -> Optional[str]:
    """
    Stage 3: 关系重排序
    
    Returns:
        输出文件路径，失败返回 None
    """
    print("\n" + "="*80)
    print("Stage 3: 关系重排序")
    print("="*80)
    
    output_file = os.path.join(args.output_dir, 'stage3_final_relation_results.json')
    
    cmd = [
        'python', str(STAGE3_SCRIPT),
        '--stage2_file', stage2_output,
        '--input_file', args.input_file,
        '--output_file', output_file,
        '--model_path', args.model_path,
        '--num_gpus', str(args.num_gpus),
    ]
    
    if run_command(cmd, "Stage 3: 关系重排序"):
        return output_file
    return None


def run_stage4_evaluation(args, stage0_output: str, stage3_output: str) -> Optional[str]:
    """
    Stage 4: 场景图评估
    
    Returns:
        输出文件路径，失败返回 None
    """
    print("\n" + "="*80)
    print("Stage 4: 场景图评估")
    print("="*80)
    
    output_file = os.path.join(args.output_dir, 'stage4_final_evaluation.json')
    
    cmd = [
        'python', str(STAGE4_SCRIPT),
        '--obj_file', stage0_output,
        '--rel_file', stage3_output,
        '--input_file', args.input_file,
        '--output_file', output_file,
        '--obj_topk', str(args.obj_topk),
        '--topk', str(args.eval_topk),
    ]
    
    if run_command(cmd, "Stage 4: 场景图评估"):
        return output_file
    return None


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(
        description='SGCLS 三阶段完整流程脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 完整流程（所有阶段）
  python run_sgcls_pipeline.py --input_file test_data.json --output_dir ./output --run_all

  # 使用已有的物体识别文件，跳过 Stage 0（最常用）
  python run_sgcls_pipeline.py \
      --obj_file /path/to/object_class_results.json \
      --input_file test_data.json --output_dir ./output --skip_stage2

  # 使用已有的物体识别文件，同时指定已有的 Stage1 结果（只做评估）
  python run_sgcls_pipeline.py \
      --obj_file /path/to/object_class_results.json \
      --stage1_output /path/to/stage1_results.json \
      --input_file test_data.json --output_dir ./output --stage4

  # 只运行特定阶段
  python run_sgcls_pipeline.py --stage0 --stage4 --input_file test_data.json --output_dir ./output

  # 从指定阶段开始（使用之前的输出）
  python run_sgcls_pipeline.py --start_from_stage 2 \
      --stage1_output ./output/stage1_sgcls_relation_results.json \
      --input_file test_data.json --output_dir ./output
        """
    )
    
    # 输入输出配置
    parser.add_argument('--input_file', type=str, default=DEFAULT_CONFIG['input_file'],
                        help=f'输入文件路径（默认: {DEFAULT_CONFIG["input_file"]}）')
    parser.add_argument('--output_dir', type=str, default=DEFAULT_CONFIG['output_dir'],
                        help=f'输出目录（默认: {DEFAULT_CONFIG["output_dir"]}）')
    parser.add_argument('--model_path', type=str, default=DEFAULT_CONFIG['model_path'],
                        help=f'Embedding 模型路径')

    # 预计算结果复用（跳过对应阶段）
    parser.add_argument('--obj_file', type=str, default=None,
                        help='已有的物体分类结果文件路径，指定后自动跳过 Stage 0')
    
    # 阶段选择
    parser.add_argument('--run_all', action='store_true',
                        help='运行所有阶段')
    parser.add_argument('--stage0', action='store_true',
                        help='运行 Stage 0: 物体分类')
    parser.add_argument('--stage1', action='store_true',
                        help='运行 Stage 1: 关系预测 SGCLS 适配')
    parser.add_argument('--stage2', action='store_true',
                        help='运行 Stage 2: CoT 生成')
    parser.add_argument('--stage3', action='store_true',
                        help='运行 Stage 3: 关系重排序')
    parser.add_argument('--stage4', action='store_true',
                        help='运行 Stage 4: 场景图评估')
    
    # 断点续传配置
    parser.add_argument('--start_from_stage', type=int, default=None,
                        help='从指定阶段开始（0-4），使用之前的输出')
    parser.add_argument('--stage0_output', type=str, default=None,
                        help='Stage 0 输出文件路径（用于断点续传）')
    parser.add_argument('--stage1_output', type=str, default=None,
                        help='Stage 1 输出文件路径（用于断点续传）')
    parser.add_argument('--stage2_output', type=str, default=None,
                        help='Stage 2 输出文件路径（用于断点续传）')
    parser.add_argument('--stage3_output', type=str, default=None,
                        help='Stage 3 输出文件路径（用于断点续传）')
    
    # 超参数配置
    parser.add_argument('--num_gpus', type=int, default=2,
                        help='使用的 GPU 数量（默认: 2）')
    parser.add_argument('--obj_topk', type=int, default=3,
                        help='物体类别 Top-K（默认: 3）')
    parser.add_argument('--eval_topk', type=int, default=100,
                        help='评估时的 K 值（默认: 100）')
    
    # Stage 2 API 配置
    parser.add_argument('--stage2_api_host', type=str, default=DEFAULT_CONFIG['stage2_api_host'],
                        help='Stage 2 API 主机地址')
    parser.add_argument('--stage2_api_ports', type=int, nargs='+', default=DEFAULT_CONFIG['stage2_api_ports'],
                        help='Stage 2 API 端口列表')
    parser.add_argument('--stage2_api_model', type=str, default=DEFAULT_CONFIG['stage2_api_model'],
                        help='Stage 2 API 模型名称')
    parser.add_argument('--stage2_max_workers', type=int, default=24,
                        help='Stage 2 最大线程数（默认: 24）')
    parser.add_argument('--stage2_max_tokens', type=int, default=2048,
                        help='Stage 2 最大生成 token 数（默认: 2048）')
    parser.add_argument('--stage2_temperature', type=float, default=0.7,
                        help='Stage 2 温度参数（默认: 0.7）')
    
    # 其他选项
    parser.add_argument('--skip_stage2', action='store_true',
                        help='跳过 Stage 2/3（CoT 生成和重排序），直接使用 Stage 1 结果评估')
    parser.add_argument('--dry_run', action='store_true',
                        help='干运行，只打印命令而不执行')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 打印配置
    print("="*80)
    print("SGCLS 三阶段完整流程")
    print("="*80)
    print(f"\n配置:")
    print(f"  输入文件: {args.input_file}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  模型路径: {args.model_path}")
    print(f"  GPU 数量: {args.num_gpus}")
    print(f"  物体 Top-K: {args.obj_topk}")
    print(f"  评估 K 值: {args.eval_topk}")
    if args.obj_file:
        print(f"  已有物体识别文件: {args.obj_file}")

    # 初始化输出文件路径
    stage_outputs = {}

    # ── 优先加载已有文件（--obj_file / --stage*_output）──────────────────────
    # --obj_file：直接指定已有的物体分类结果，跳过 Stage 0
    if args.obj_file:
        if not os.path.exists(args.obj_file):
            print(f"❌ 错误: 指定的物体识别文件不存在: {args.obj_file}")
            return
        stage_outputs[0] = args.obj_file
        print(f"\n✅ 使用已有物体识别文件: {args.obj_file}")

    # --stage0_output / --stage1_output 等断点续传参数
    if args.stage0_output and 0 not in stage_outputs:
        if not os.path.exists(args.stage0_output):
            print(f"❌ 错误: stage0_output 文件不存在: {args.stage0_output}")
            return
        stage_outputs[0] = args.stage0_output
    if args.stage1_output:
        if not os.path.exists(args.stage1_output):
            print(f"❌ 错误: stage1_output 文件不存在: {args.stage1_output}")
            return
        stage_outputs[1] = args.stage1_output
    if args.stage2_output:
        if not os.path.exists(args.stage2_output):
            print(f"❌ 错误: stage2_output 文件不存在: {args.stage2_output}")
            return
        stage_outputs[2] = args.stage2_output
    if args.stage3_output:
        if not os.path.exists(args.stage3_output):
            print(f"❌ 错误: stage3_output 文件不存在: {args.stage3_output}")
            return
        stage_outputs[3] = args.stage3_output

    if stage_outputs:
        print(f"\n📦 已载入的预计算结果:")
        stage_names = {0: 'Stage 0 (物体分类)', 1: 'Stage 1 (关系预测)',
                       2: 'Stage 2 (CoT生成)', 3: 'Stage 3 (关系重排序)'}
        for s, path in sorted(stage_outputs.items()):
            print(f"   {stage_names.get(s, f'Stage {s}')}: {path}")

    # ── 确定要运行的阶段 ────────────────────────────────────────────────────
    if args.run_all:
        run_stages = {0, 1, 2, 3, 4}
    else:
        run_stages = set()
        if args.stage0: run_stages.add(0)
        if args.stage1: run_stages.add(1)
        if args.stage2: run_stages.add(2)
        if args.stage3: run_stages.add(3)
        if args.stage4: run_stages.add(4)

    # 如果指定了 start_from_stage，自动包含后续阶段
    if args.start_from_stage is not None:
        for s in range(args.start_from_stage, 5):
            run_stages.add(s)

    # 如果没有指定任何阶段，根据已有结果自动推断
    if not run_stages:
        if stage_outputs:
            # 从第一个未完成的阶段开始
            for s in range(5):
                if s not in stage_outputs:
                    for remaining in range(s, 5):
                        run_stages.add(remaining)
                    break
            print(f"\n⚠️  未指定运行阶段，根据已有结果自动从 Stage {min(run_stages)} 开始")
        else:
            print("\n⚠️  未指定阶段，默认运行所有阶段")
            run_stages = {0, 1, 2, 3, 4}

    # 已有结果的阶段不需要重新运行
    for s in list(run_stages):
        if s in stage_outputs:
            run_stages.discard(s)

    # 如果 skip_stage2，移除阶段 2 和 3
    if args.skip_stage2:
        print("\n⚠️  跳过 Stage 2/3（CoT 生成和重排序）")
        run_stages.discard(2)
        run_stages.discard(3)

    print(f"\n将运行阶段: {sorted(run_stages)}")
    print("="*80)
    
    # 干运行模式
    if args.dry_run:
        print("\n🔍 干运行模式（只打印命令，不执行）")
        # TODO: 打印将要执行的命令
        return
    
    # 执行各阶段
    total_start_time = time.time()
    
    # Stage 0: 物体分类
    if 0 in run_stages:
        result = run_stage0_object_classification(args)
        if result:
            stage_outputs[0] = result
        else:
            print("❌ Stage 0 失败，终止流程")
            return

    # Stage 1: 关系预测
    if 1 in run_stages:
        if 0 not in stage_outputs:
            print("❌ 缺少 Stage 0 输出（物体分类结果），无法运行 Stage 1")
            print("   提示: 使用 --obj_file /path/to/object_results.json 指定已有的物体分类结果")
            return
        result = run_stage1_relation_prediction(args, stage_outputs[0])
        if result:
            stage_outputs[1] = result
        else:
            print("❌ Stage 1 失败，终止流程")
            return

    # Stage 2: CoT 生成（如果未跳过）
    if 2 in run_stages and not args.skip_stage2:
        if 1 not in stage_outputs:
            print("❌ 缺少 Stage 1 输出，无法运行 Stage 2")
            return
        result = run_stage2_cot_generation(args, stage_outputs[1])
        if result:
            stage_outputs[2] = result
        else:
            print("⚠️  Stage 2 失败，将使用 Stage 1 结果继续")
            stage_outputs[2] = None
    
    # Stage 3: 关系重排序（如果未跳过）
    if 3 in run_stages and not args.skip_stage2:
        stage2_input = stage_outputs.get(2) or stage_outputs.get(1)
        if not stage2_input:
            print("❌ 缺少 Stage 2/1 输出，无法运行 Stage 3")
            return
        result = run_stage3_relation_reranking(args, stage2_input)
        if result:
            stage_outputs[3] = result
        else:
            print("⚠️  Stage 3 失败，将使用 Stage 1 结果评估")
            stage_outputs[3] = stage_outputs[1]
    
    # Stage 4: 场景图评估
    if 4 in run_stages:
        # 确定用于评估的关系预测结果
        rel_output = stage_outputs.get(3) or stage_outputs.get(1)
        if not rel_output:
            print("❌ 缺少关系预测输出，无法运行 Stage 4")
            return
        
        if 0 not in stage_outputs:
            print("❌ 缺少 Stage 0 输出，无法运行 Stage 4")
            return
        
        result = run_stage4_evaluation(args, stage_outputs[0], rel_output)
        if result:
            stage_outputs[4] = result
    
    # 打印最终结果
    total_elapsed = time.time() - total_start_time
    
    print("\n" + "="*80)
    print("完整流程执行完毕")
    print("="*80)
    print(f"\n总耗时: {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)")
    
    print(f"\n输出文件:")
    for stage, filepath in sorted(stage_outputs.items()):
        if filepath:
            summary = load_json_summary(filepath)
            print(f"  Stage {stage}: {filepath}")
            if summary:
                for key, value in summary.items():
                    if isinstance(value, float):
                        print(f"            {key}: {value:.4f}")
                    else:
                        print(f"            {key}: {value}")
    
    # 最终评估结果
    if 4 in stage_outputs and stage_outputs[4]:
        print("\n" + "="*80)
        print("最终评估结果")
        print("="*80)
        summary = load_json_summary(stage_outputs[4])
        if summary:
            print(f"Recall@{args.eval_topk}:     {summary.get('recall@k', 0):.4f} ({summary.get('recall@k', 0)*100:.2f}%)")
            print(f"Mean Recall@{args.eval_topk}: {summary.get('mean_recall@k', 0):.4f} ({summary.get('mean_recall@k', 0)*100:.2f}%)")
            print(f"有效谓词数: {summary.get('total_gt', 0)}")
    
    print("\n✅ 所有阶段执行完毕!")


if __name__ == '__main__':
    main()
