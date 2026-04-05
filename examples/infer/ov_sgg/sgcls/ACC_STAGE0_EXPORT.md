# 使用 ACC (GroundingDINO) 导出 SGCLS `stage0` 物体分类结果

本流程在 [ACC](https://github.com/HKUST-LongGroup/ACC) 仓库内完成推理与导出，生成与 `clip_object_classifier.py` / `sgcls_evaluator*.py` 相同格式的 `stage0_object_class_results.json`。

## 1. 环境

- 按 ACC 官方 `README.md`：`bash install.sh`，并编译 `GroundingDINO`。
- 下载论文 checkpoint（README 中 SharePoint 链接）。

## 2. 数据

### 2.1 标准 VG（HDF5）

按 `ACC/datasets/data.md` 准备：

```
<DATA_PATH>/vg/VG_100K/
<DATA_PATH>/vg/stanford_filtered/VG-SGG.h5
<DATA_PATH>/vg/stanford_filtered/VG-SGG-dicts.json
<DATA_PATH>/vg/stanford_filtered/image_data.json
```

（可与 OvSGTR / Scene-Graph-Benchmark 说明对齐；`vg_roidb_key` 在 config 里常为 `split_GLIPunseen`。）

### 2.2 自定义 JSON 列表（如 RAHP `test_2000_images.json`）

无需 `VG-SGG.h5`。准备：

- 测试列表 JSON：顶层数组，每项含 `image_id`、`image_path`（绝对路径）、`objects`（`id`, `class_name`, `bbox` 为 `[x1,y1,x2,y2]` 像素坐标）、`relations`（`subject_id`, `object_id`, `predicate`）。
- `VG-SGG-dicts.json`（或带属性的 `VG-SGG-dicts-with-attri.json`，与 ACC `data.md` 一致）：用于类名/谓词 id。
- **BERT 文本塔**（`bert-base-uncased`）：计算节点若不能访问 `huggingface.co`，需使用**本地目录**（含 tokenizer 与权重）。可在导出脚本中通过环境变量 `ACC_BERT_PATH` 指定；`export_stage0_to_ms_swift.sh` 若检测到默认路径存在也会自动传入 `text_encoder_type=...`。

**默认配置（本仓库已接入）**：`ACC/util/rahp_defaults.py` 会在对应文件存在时，为 `--vg_test_json`、`--vg_dict_file` 填好 RAHP 路径；也可设环境变量 `RAHP_VG150_ROOT` 指向你的 VG150 根目录。

导出时可显式写 `--dataset_file vg_test_json --vg_test_json <列表.json>`；若 dict 不在 `<DATA_PATH>/vg/stanford_filtered/`，再加 `--vg_dict_file`（默认可用 `VG-SGG-dicts-with-attri.json`）。`export_stage0_to_ms_swift.sh` 在未设置 `VG_TEST_JSON` 时，若检测到默认路径下的 `test_2000_images.json` 存在，会自动切到 `vg_test_json` 模式。

```bash
# 可选：手动指定（覆盖默认）
export VG_TEST_JSON=/public/home/xiaojw2025/Workspace/RAHP/DATASET/VG150/test_2000_images.json
export VG_DICT_FILE=/path/to/VG-SGG-dicts-with-attri.json
bash scripts/export_stage0_to_ms_swift.sh ...
```

## 3. 导出命令

在 **ACC 仓库根目录**（例如 `/public/home/xiaojw2025/ACC`）执行：

**多卡（几张卡几个进程）**：先指定可见 GPU，再跑脚本（`engine.py` 会在 rank0 合并各卡 stage0 结果）：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3   # 例：4 卡
bash scripts/export_stage0_to_ms_swift.sh ...
```

```bash
# 可选：指定 config（默认 Swin-B ovr）
export ACC_CONFIG=config/vg/ACC_SwinB_ovr.py

bash scripts/export_stage0_to_ms_swift.sh \
  <DATA_PATH> \
  ./outputs/acc_stage0_run \
  /path/to/your_checkpoint.pth \
  /public/home/xiaojw2025/Data/sgcls_results/stage0_acc_object_class_results.json
```

脚本会调用 `main.py --eval`，并设置 `use_gt_box=True`、`batch_size=1`。在 **给定 GT 框** 的 predcls 后处理路径下，ACC 的 `PostProcess` **仅支持 batch_size=1**（见 `groundingdino.py` 中断言），因此 **无法用更大 batch 加速** 本导出。在评估循环中写出：

- 每个 GT 物体一行：`obj_id` = `{image_id}_{json_object_id}`，其中 **`json_object_id` 来自 `objects[].id`**（与 `relations` 里 `subject_id` / `object_id` 一致），从而与 `sgcls_evaluator.py` 里复合键 `f"{image_id}_{subject_id}"` 对齐。
- **`dataset_file=vg_test_json` 且 `--export_stage0_json` 跑 test**：自动 **`merge_iou_gt=False`**（不做 IoU>0.9 同类框合并），否则合并后物体个数/顺序会与 JSON id 不一致。普通 test 评估仍默认合并（与旧行为一致）；若需与 JSON 严格一一对应，可加 `--no_merge_iou_gt`。

## 4. 实现说明（已写入 ACC 代码）

- `util/export_stage0_utils.py`：用 `pred_logits` 与 `PostProcess.get_positive_map` 得到 150 类分数，按 Hungarian `matcher` 将 query 对齐到每个 GT 框；若 `target` 含 `object_ids`，则 `obj_id` 使用 **JSON 物体 id**（见上）。
- `engine.py`：`--export_stage0_json` 时在 `evaluate` 末尾写 JSON；**带该参数时会跳过 SGG 完整 COCO 评估**（仅 stage0 导出更快，且避免 pycocotools 与预测格式边角问题）。
- `main.py`：新增参数 `--export_stage0_json`；可选 `--vg_test_json`、`--vg_dict_file`（`dataset_file=vg_test_json`）；可选 `--no_merge_iou_gt`。
- `datasets/vg_test_json.py`：从 JSON 列表构建与 VG 对齐的 Dataset；每条标注存 `object_ids`；`merge_iou_gt` 控制是否与 VG 一致做 GT 框合并。

## 5. 接 ms-swift 评估

```bash
cd /public/home/xiaojw2025/ms-swift/examples/infer/ov_sgg/sgcls
python sgcls_evaluator_rahp.py \
  --obj_file /public/home/xiaojw2025/Data/sgcls_results/stage0_acc_object_class_results.json
```

## 6. 注意

- **多卡**：`CUDA_VISIBLE_DEVICES` 设几张卡即几进程；`engine.py` 已 **`all_gather` 合并** 各卡 stage0 缓冲，**rank 0 写完整 JSON**。
- **batch**：本导出固定 **`batch_size=1`**（`use_gt_box` / predcls）；与纯检测大 batch 不同。
- **与论文指标**：ACC 自带 SGG 评估仍为 `sgdet` 模式；本导出仅用于把 **物体分类分数** 接到你的 VLM 关系推理管线。
