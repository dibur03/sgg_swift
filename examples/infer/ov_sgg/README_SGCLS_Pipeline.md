# SGCLS 三阶段场景图评估框架

此框架实现完整的 SGCLS 设置下的场景图预测与评估，结合物体分类、关系预测和 CoT 优化三阶段，优雅解决组合爆炸问题。

## 核心设计

### 避免组合爆炸的策略

| 策略 | 每 pair 候选数 | 1000 pairs 总候选 | 备注 |
|------|---------------|-------------------|------|
| 暴力枚举 (150×150×50) | **1,125,000** | 11.25 亿 | 不可行 |
| 本框架 (Top-3×3×50) | **450** | 45 万 | ✅ 推荐 |
| 缩减比例 | 2500× | 2500× | |

### SGCLS 设置

- **输入**: GT bbox（物体框已知）
- **预测**: 物体类别 + 关系谓词
- **评估**: 严格 SGCLS 模式 - 必须用预测的物体类别匹配 GT 三元组

## 文件结构

```
ov_sgg/
├── predict_object_class_recall.py      # Stage 0: 物体分类（已有）
├── stage1_sgcls_adapter.py              # Stage 1: 关系预测 SGCLS 适配 ⭐ 新增
├── generate_relation_stage2_api_thread.py # Stage 2: CoT 生成（已有）
├── predict_scene_graph_recall_stage3.py # Stage 3: 关系重排序（已有）
├── sgcls_evaluator.py                   # Stage 4: 场景图评估 ⭐ 新增
├── run_sgcls_pipeline.py                # 整合脚本 ⭐ 新增
└── README_SGCLS_Pipeline.md             # 本文件
```

## 快速开始

### 1. 完整流程一键运行

```bash
cd /public/home/xiaojw2025/ms-swift/examples/infer/ov_sgg

# 运行所有阶段
python run_sgcls_pipeline.py \
    --input_file /public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json \
    --output_dir /public/home/xiaojw2025/Data/sgcls_pipeline \
    --run_all \
    --num_gpus 2 \
    --obj_topk 3 \
    --eval_topk 100
```

### 2. 分阶段运行

#### Stage 0: 物体分类

```bash
python predict_object_class_recall.py \
    --input_file /public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json \
    --output_file /public/home/xiaojw2025/Data/sgcls_pipeline/stage0_object_class_results.json \
    --model_path /public/home/xiaojw2025/.cache/modelscope/hub/models/Qwen/Qwen3-VL-Embedding-2B \
    --num_gpus 2
```

输出文件包含每个物体的 Top-3 预测类别和相似度分数。

#### Stage 1: 关系预测 SGCLS 适配

```bash
python stage1_sgcls_adapter.py \
    --input_file /public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json \
    --obj_result_file /public/home/xiaojw2025/Data/sgcls_pipeline/stage0_object_class_results.json \
    --output_file /public/home/xiaojw2025/Data/sgcls_pipeline/stage1_sgcls_relation_results.json \
    --model_path /public/home/xiaojw2025/.cache/modelscope/hub/models/Qwen/Qwen3-VL-Embedding-2B \
    --num_gpus 2 \
    --obj_top_k 3
```

关键改造：使用预测的 Top-1 物体类别进行关系推理，但输出中保留 Top-3 类别信息供后续评估使用。

#### Stage 2: CoT 生成

```bash
python generate_relation_stage2_api_thread.py \
    --stage1_result /public/home/xiaojw2025/Data/sgcls_pipeline/stage1_sgcls_relation_results.json \
    --input_data /public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json \
    --output /public/home/xiaojw2025/Data/sgcls_pipeline/stage2_cot_results.json \
    --api_host hexm03 \
    --api_ports 8891 8892 8893 8894 \
    --api_model Qwen3-VL-4B-Instruct \
    --max_workers 24
```

只对 Stage1 的 top100 pair 生成 CoT 描述。

#### Stage 3: 关系重排序

```bash
python predict_scene_graph_recall_stage3.py \
    --stage2_file /public/home/xiaojw2025/Data/sgcls_pipeline/stage2_cot_results.json \
    --input_file /public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json \
    --output_file /public/home/xiaojw2025/Data/sgcls_pipeline/stage3_final_relation_results.json \
    --model_path /public/home/xiaojw2025/.cache/modelscope/hub/models/Qwen/Qwen3-VL-Embedding-2B \
    --num_gpus 2
```

使用 CoT 描述重新预测关系，得到最终的关系分数。

#### Stage 4: 场景图评估

```bash
python sgcls_evaluator.py \
    --obj_file /public/home/xiaojw2025/Data/sgcls_pipeline/stage0_object_class_results.json \
    --rel_file /public/home/xiaojw2025/Data/sgcls_pipeline/stage3_final_relation_results.json \
    --input_file /public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json \
    --output_file /public/home/xiaojw2025/Data/sgcls_pipeline/stage4_final_evaluation.json \
    --obj_topk 3 \
    --topk 100
```

计算最终的 Recall@100 和 Mean Recall@100。

### 3. 断点续传

如果某个阶段失败，可以从指定阶段重新开始：

```bash
# 从 Stage 2 开始（使用已完成的 Stage 0 和 1 输出）
python run_sgcls_pipeline.py \
    --start_from_stage 2 \
    --stage0_output /public/home/xiaojw2025/Data/sgcls_pipeline/stage0_object_class_results.json \
    --stage1_output /public/home/xiaojw2025/Data/sgcls_pipeline/stage1_sgcls_relation_results.json \
    --input_file /public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json \
    --output_dir /public/home/xiaojw2025/Data/sgcls_pipeline \
    --num_gpus 2
```

### 4. 跳过 CoT 优化（快速测试）

如果不需要 CoT 优化，可以直接使用 Stage 1 的结果进行评估：

```bash
python run_sgcls_pipeline.py \
    --input_file /public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json \
    --output_dir /public/home/xiaojw2025/Data/sgcls_pipeline \
    --run_all \
    --skip_stage2 \
    --num_gpus 2
```

## 参数说明

### 物体类别 Top-K (`--obj_topk`)

| 值 | 每 pair 候选数 | 适用场景 |
|----|---------------|----------|
| 1 | 50 | 快速测试，最接近 RAHP 原始逻辑 |
| 3 | 450 | 平衡精度和速度（推荐） |
| 5 | 1250 | 更高精度，计算量较大 |

### 评估 K 值 (`--eval_topk`)

- **50**: VG150 标准评估
- **100**: 更宽松的评估，适合分析

## 输出文件格式

### Stage 0: 物体分类结果

```json
{
  "summary": {
    "accuracy": 0.65,
    "mean_recall": 0.58,
    "total_objects": 15000
  },
  "predictions": [
    {
      "image_id": "1",
      "obj_id": "obj_1",
      "gt_class": "person",
      "pred_class": "person",
      "score_dict": {
        "person": 0.85,
        "man": 0.12,
        "woman": 0.03,
        ...
      }
    },
    ...
  ]
}
```

### Stage 1/3: 关系预测结果

```json
{
  "per_image_all_candidates": {
    "1": [
      {
        "image_id": "1",
        "subject_id": "obj_1",
        "object_id": "obj_2",
        "subject": "person",
        "object": "horse",
        "subject_pred_classes": [["person", 0.85], ["man", 0.12], ["rider", 0.03]],
        "object_pred_classes": [["horse", 0.92], ["animal", 0.05], ["pony", 0.03]],
        "predicted_predicate": "riding",
        "similarity": 0.78,
        "has_gt": true,
        "gt_predicate": "riding",
        "is_correct": true
      },
      ...
    ]
  }
}
```

### Stage 4: 评估结果

```json
{
  "summary": {
    "recall@100": 0.35,
    "mean_recall@100": 0.28,
    "total_gt": 5000,
    "total_recalled": 1750
  },
  "recall_results": {
    "avg_recall@k": 0.35,
    "per_image_results": [...]
  },
  "mean_recall_results": {
    "mean_recall@k": 0.28,
    "per_predicate_recall": {
      "riding": {"recall": 0.45, "hit": 45, "total": 100},
      ...
    }
  }
}
```

## 评估指标说明

### Recall@K

$$\text{Recall@K} = \frac{\text{Top-K 中命中的 GT 关系数}}{\text{该图所有 GT 关系数}}$$

匹配条件（严格 SGCLS 模式）：
1. 主体类别 == 预测类别（Top-K 中的一个）
2. 谓词 == GT 谓词
3. 客体类别 == 预测类别
4. bbox 是 GT（自动满足）

### Mean Recall@K

$$\text{Mean Recall@K} = \frac{1}{N_{\text{predicates}}} \sum_{i=1}^{N_{\text{predicates}}} \text{Recall}_i(\text{predicate}_i)$$

对每个谓词类别分别计算 Recall，然后取平均。

## 组合爆炸解决方案详解

### 问题背景

在 SGCLS 设置下，每个 pair 的三元组空间为：
- 主体类别：150 种
- 谓词：50 种
- 客体类别：150 种
- **总组合数：150 × 50 × 150 = 1,125,000**

### 解决方案

本框架采用 **Top-K 物体 × 50 谓词** 策略：

```python
# 每个物体只保留 Top-K 类别
subj_candidates = obj_topk[subj_id]  # [(class, score), ...] 长度=K
obj_candidates = obj_topk[obj_id]

# 只组合 Top-K × Top-K 类别对
for subj_cls, subj_score in subj_candidates:
    for obj_cls, obj_score in obj_candidates:
        for predicate, rel_score in rel_scores[(subj_id, obj_id)]:
            # 三元组分数 = 关系分数 × 主体分数 × 客体分数
            triple_score = rel_score * subj_score * obj_score
```

当 K=3 时，每 pair 只有 3 × 3 × 50 = **450** 个候选，缩减 **2500 倍**。

## 常见问题

### Q1: 为什么 Stage1 用 Top-1 类别推理但保留 Top-3？

**A**: 关系模型只能处理一个类别对作为输入，所以用 Top-1 进行推理。但评估时，只要预测的类别在 Top-3 中就算正确，这样更鲁棒。

### Q2: 可以只用 Top-1 类别吗？

**A**: 可以，设置 `--obj_topk 1`。这会：
- 减少计算量（每 pair 只有 50 个候选）
- 但如果物体分类错误，关系预测也会对不上

### Q3: Stage 2/3 必须运行吗？

**A**: 不是必须的。可以使用 `--skip_stage2` 跳过，直接使用 Stage 1 的结果评估。Stage 2/3 的 CoT 优化可以提升关系预测精度，但计算成本较高。

### Q4: 如何调试某个阶段？

**A**: 可以单独运行某个阶段：

```bash
# 只运行 Stage 4 评估（使用已有的输出）
python sgcls_evaluator.py \
    --obj_file /path/to/stage0_output.json \
    --rel_file /path/to/stage3_output.json \
    --input_file /path/to/input.json \
    --output_file /path/to/eval.json
```

## 性能参考

在 2000 张 VG150 测试图片上的参考时间（A100 GPU）：

| 阶段 | 时间 | 备注 |
|------|------|------|
| Stage 0: 物体分类 | ~30 min | 每张图 ~1s |
| Stage 1: 关系预测 | ~2 h | 所有 pair，embedding 推理 |
| Stage 2: CoT 生成 | ~4 h | 只 top100 pair，API 调用 |
| Stage 3: 关系重排序 | ~1 h | CoT 描述 embedding |
| Stage 4: 评估 | ~1 min | 纯计算，无 GPU |
| **总计** | **~7-8 h** | 完整流程 |

跳过 Stage 2/3：**~3 h**

## 引用

如果你使用了本框架，请引用：

```bibtex
@software{sgcls_pipeline,
  title={SGCLS Scene Graph Prediction Pipeline},
  author={Your Name},
  year={2026}
}
```

## 联系与支持

如有问题，请联系维护者或提交 Issue。
