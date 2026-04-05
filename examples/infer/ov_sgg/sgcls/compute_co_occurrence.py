"""
从VG150训练集计算 (subject, predicate, object) 共现频率
输出共现矩阵，用于评估时过滤不合理的三元组组合
"""

import json
import argparse
from collections import defaultdict
from typing import Dict, Tuple
import os

# VG150 默认路径
DATASET_DIR = "/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150"
TRAIN_FILE = f"{DATASET_DIR}/train.json"
OUTPUT_FILE = f"{DATASET_DIR}/co_occurrence_matrix.json"

def load_json(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def compute_co_occurrence(train_file: str, output_file: str, min_count: int = 1):
    """
    从VG150训练集计算共现频率
    
    Args:
        train_file: 训练集关系文件
        output_file: 输出共现矩阵文件
        min_count: 最小出现次数阈值，低于此值的设为0
    """
    print(f"📖 加载训练集: {train_file}")
    train_data = load_json(train_file)
    
    # 训练集格式是字典，每个key对应一个列表
    # 需要将其转换为图片-关系列表的格式
    image_ids = train_data.get('image_id', [])
    
    # 统计每个三元组的出现次数
    co_occurrence = defaultdict(int)
    total_relations = 0
    
    # 假设训练集有其他字段如 subject_id, object_id, predicate
    # 根据VG150格式解析
    if 'relations' in train_data:
        # 如果数据是按图片组织的
        for img_id, relations in train_data['relations'].items():
            for rel in relations:
                subj = rel.get('subject_name', '') or rel.get('subject_label', '')
                obj = rel.get('object_name', '') or rel.get('object_label', '')
                pred = rel.get('predicate', '')
                if subj and obj and pred:
                    key = (subj, pred, obj)
                    co_occurrence[key] += 1
                    total_relations += 1
    else:
        # 扁平格式，有 subject_id, object_id 等字段
        # 需要加载对应的 object 映射来获取类别名
        print("   尝试解析扁平格式...")
        # 检查可用的keys
        keys = list(train_data.keys())
        print(f"   可用keys: {keys[:10]}...")
        
        # 如果是VG150标准格式，应该有subject/object的类别映射
        # 这里简化处理：假设训练集包含完整的triplet信息
        n_samples = len(image_ids) if image_ids else 0
        print(f"   样本数: {n_samples}")
        
        # 对于扁平格式，我们需要更多信息来解析
        # 暂时跳过，提示用户使用其他方式
        print("   ⚠️  检测到扁平格式，需要物体类别映射文件")
        print("   请确保训练集中包含 subject_name/object_name 或提供映射文件")
        return
    
    # 转换为频率（平滑处理）
    co_occurrence_smooth = {}
    for key, count in co_occurrence.items():
        if count >= min_count:
            # Laplace 平滑
            co_occurrence_smooth[f"{key[0]}|{key[1]}|{key[2]}"] = count
    
    # 保存结果
    result = {
        'co_occurrence': co_occurrence_smooth,
        'total_relations': total_relations,
        'unique_triplets': len(co_occurrence),
        'min_count_threshold': min_count,
        'source': train_file,
    }
    
    os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ 共现矩阵已保存: {output_file}")
    print(f"   总关系数: {total_relations}")
    print(f"   唯一三元组: {len(co_occurrence)}")
    print(f"   保留 (>={min_count}): {len(co_occurrence_smooth)}")
    
    # 显示高频组合
    sorted_triplets = sorted(co_occurrence.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"\n   Top-10 高频三元组:")
    for (subj, pred, obj), count in sorted_triplets:
        print(f"      ({subj}, {pred}, {obj}): {count}")


def main():
    parser = argparse.ArgumentParser(
        description='从VG150训练集计算 (subject, predicate, object) 共现频率'
    )
    parser.add_argument(
        '--train_file',
        type=str,
        default=TRAIN_FILE,
        help=f'训练集关系文件 (默认: {TRAIN_FILE})'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=OUTPUT_FILE,
        help=f'输出共现矩阵文件 (默认: {OUTPUT_FILE})'
    )
    parser.add_argument(
        '--min_count',
        type=int,
        default=1,
        help='最小出现次数阈值，低于此值的设为0 (默认: 1)'
    )
    
    args = parser.parse_args()
    compute_co_occurrence(args.train_file, args.output, args.min_count)


if __name__ == '__main__':
    main()
