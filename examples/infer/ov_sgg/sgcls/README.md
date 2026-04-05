# SGCLS 场景图推理与评估代码

此目录包含 SGCLS (Scene Graph Classification) 设置下的完整场景图预测与评估流程代码。

## 目录结构

```
sgcls/
├── predict_object_class_recall.py        # Stage 0: 目标识别 (Object Classification)
├── stage1_sgcls_adapter.py               # Stage 1: 一阶段关系推理筛选
├── generate_relation_stage2_api_thread.py # Stage 2: CoT 描述生成 (API调用)
├── predict_scene_graph_recall_stage3.py  # Stage 3: 基于CoT的关系重排序
├── sgcls_evaluator.py                    # 评估器 (完整流程评估)
├── evaluate_offline.py                   # 离线评估脚本
├── combine_object_relation_scores.py     # 分数融合评估
├── run_sgcls_pipeline.py                 # 管道编排脚本
└── README.md                             # 本文件
```

## 各脚本职责

### 推理阶段

| 阶段 | 脚本 | 职责 | 输入 | 输出 |
|------|------|------|------|------|
| Stage 0 | `predict_object_class_recall.py` | 目标识别 | VG150测试数据 (GT bbox) | 每个物体的 Top-K 预测类别 |
| Stage 1 | `stage1_sgcls_adapter.py` | 一阶段关系推理 | GT bbox + 预测类别 | 每个 pair 的 50 个谓词分数 |
| Stage 2 | `generate_relation_stage2_api_thread.py` | CoT描述生成 | Stage1 Top-100 pair | CoT风格关系描述 |
| Stage 3 | `predict_scene_graph_recall_stage3.py` | 基于CoT重排序 | CoT描述 | 最终关系分数 |

### 评估阶段

| 脚本 | 职责 | 说明 |
|------|------|------|
| `sgcls_evaluator.py` | 完整流程评估 | 加载 Stage 0 + Stage 3 结果，计算 Recall@100 / Mean Recall@100 |
| `evaluate_offline.py` | 离线评估 | 对已有结果进行评估，支持调整评估参数 |
| `combine_object_relation_scores.py` | 分数融合 | 计算 triple_score = rel_score × obj_score × obj_score |

### 管道编排

| 脚本 | 职责 |
|------|------|
| `run_sgcls_pipeline.py` | 串联所有阶段，支持断点续传和灵活配置 |

## 默认路径配置

所有脚本使用统一的默认路径配置，便于快速运行：

| 配置项 | 路径 |
|--------|------|
| **数据目录** | `/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150` |
| **输出目录** | `/public/home/xiaojw2025/Data/sgcls_results` |
| **测试数据** | `test_2000_images.json` |
| **模型路径** | `~/.cache/modelscope/hub/models/Qwen/Qwen3-VL-Embedding-2B` |

### 各阶段默认文件

| 阶段 | 默认输入 | 默认输出 |
|------|----------|----------|
| Stage 0 | `test_2000_images.json` | `stage0_object_class_results.json` |
| Stage 1 | `stage0_object_class_results.json` | `stage1_sgcls_relation_results.json` |
| Stage 2 | `stage1_sgcls_relation_results.json` | `stage2_cot_results.json` |
| Stage 3 | `stage2_cot_results.json` | `stage3_final_relation_results.json` |
| 评估 | Stage 0 + Stage 3 输出 | `evaluation_results.json` |

## 数据流

```
VG150测试数据
    │
    ▼
Stage 0: predict_object_class_recall.py
    │ 输出: stage0_object_class_results.json
    │       (物体 Top-K 预测)
    ▼
Stage 1: stage1_sgcls_adapter.py
    │ 输出: stage1_sgcls_relation_results.json
    │       (关系 50 谓词分数)
    ▼
Stage 2: generate_relation_stage2_api_thread.py
    │ 输出: stage2_cot_results.json
    │       (CoT 描述)
    ▼
Stage 3: predict_scene_graph_recall_stage3.py
    │ 输出: stage3_final_relation_results.json
    │       (最终关系分数)
    ▼
评估: sgcls_evaluator.py / evaluate_offline.py
    │
    ▼
Recall@100 / Mean Recall@100
```

## 使用方式

### 方式一：使用管道脚本（推荐）

完整流程（所有阶段）：
```bash
python run_sgcls_pipeline.py \
    --input_file /path/to/test_2000_images.json \
    --output_dir /path/to/output \
    --run_all
```

使用已有物体识别结果，跳过 Stage 0：
```bash
python run_sgcls_pipeline.py \
    --obj_file /path/to/stage0_object_class_results.json \
    --input_file /path/to/test_2000_images.json \
    --output_dir /path/to/output \
    --skip_stage2
```

仅做评估（已有所有阶段结果）：
```bash
python run_sgcls_pipeline.py \
    --obj_file /path/to/stage0_object_class_results.json \
    --stage1_output /path/to/stage1_sgcls_relation_results.json \
    --stage3_output /path/to/stage3_final_relation_results.json \
    --input_file /path/to/test_2000_images.json \
    --output_dir /path/to/output \
    --stage4
```

### 方式二：单独运行各阶段

Stage 0 - 目标识别：
```bash
python predict_object_class_recall.py \
    --input_file /path/to/test_2000_images.json \
    --output_file /path/to/stage0_object_class_results.json \
    --model_path /path/to/Qwen3-VL-Embedding-2B \
    --num_gpus 4
```

Stage 1 - 关系推理：
```bash
python stage1_sgcls_adapter.py \
    --input_file /path/to/test_2000_images.json \
    --obj_result_file /path/to/stage0_object_class_results.json \
    --output_file /path/to/stage1_sgcls_relation_results.json \
    --model_path /path/to/Qwen3-VL-Embedding-2B \
    --num_gpus 4
```

Stage 2 - CoT生成（需要API服务）：
```bash
python generate_relation_stage2_api_thread.py \
    --stage1_result /path/to/stage1_sgcls_relation_results.json \
    --input_data /path/to/test_2000_images.json \
    --output /path/to/stage2_cot_results.json \
    --api_host hexm03 \
    --api_ports 8891,8892,8893,8894 \
    --api_model Qwen3-VL-4B-Instruct
```

Stage 3 - 关系重排序：
```bash
python predict_scene_graph_recall_stage3.py \
    --stage2_file /path/to/stage2_cot_results.json \
    --input_file /path/to/test_2000_images.json \
    --output_file /path/to/stage3_final_relation_results.json \
    --model_path /path/to/Qwen3-VL-Embedding-2B \
    --num_gpus 4
```

### 方式三：离线评估

使用已有结果进行评估（可调整评估参数）：
```bash
python evaluate_offline.py \
    --obj_file /path/to/stage0_object_class_results.json \
    --rel_file /path/to/stage1_sgcls_relation_results.json \
    --input_file /path/to/test_2000_images.json \
    --obj_topk 3 \
    --topk 100 \
    --output_file /path/to/eval_results.json
```

## 输入/输出文件格式

### Stage 0 输出 (object_class_results.json)

```json
{
  "summary": {
    "accuracy": 0.85,
    "total_objects": 10000,
    "model_path": "..."
  },
  "predictions": [
    {
      "obj_id": "123",
      "image_id": "456",
      "gt_class": "person",
      "pred_class": "person",
      "score_dict": {
        "person": 0.92,
        "dog": 0.05,
        ...
      }
    }
  ]
}
```

### Stage 1 输出 (sgcls_relation_results.json)

```json
{
  "summary": {
    "avg_recall@50": 0.35,
    "total_images": 2000
  },
  "per_image_candidates": {
    "image_001": [
      {
        "subject_id": "obj_1",
        "object_id": "obj_2",
        "subject": "person",
        "object": "bicycle",
        "predicted_predicate": "riding",
        "similarity": 0.78,
        "is_correct": true
      }
    ]
  }
}
```

### Stage 2 输出 (cot_results.json)

```json
{
  "results": [
    {
      "image_id": "image_001",
      "subject_id": "obj_1",
      "object_id": "obj_2",
      "subject": "person",
      "object": "bicycle",
      "stage2_generated_description": "The person is riding the bicycle."
    }
  ]
}
```

### Stage 3 输出 (final_relation_results.json)

同 Stage 1 格式，但 similarity 分数基于 CoT 重新计算。

## 评估指标

- **Recall@100**: 每张图片取 Top-100 三元组，计算召回率后取平均
- **Mean Recall@100**: 每个谓词类别的 Recall@100 取平均

计算方式：
```
triple_score = rel_score × obj_subj_score × obj_obj_score
```

组合爆炸避免：
- 暴力枚举: 150×150×50 = 1,125,000 / pair
- SGCLS方案: Top-3×Top-3×50 = 450 / pair
- 缩减比例: 2500x

## 注意事项

1. **GPU需求**: Stage 0/1/3 需要 GPU，建议使用 2-4 个 GPU
2. **Stage 2 API**: 需要外部 CoT API 服务（如 vLLM 部署的 Qwen3-VL-4B-Instruct）
3. **内存**: 大型 JSON 结果文件可能占用较多内存，评估时注意
4. **默认路径**: 脚本内默认路径指向 `/public/home/xiaojw2025/...`，根据实际部署调整

## 参考

- ms-swift 框架: https://github.com/modelscope/ms-swift
- VG150 数据集: Visual Genome 150 类别子集
