python /public/home/xiaojw2025/ms-swift/examples/infer/ov_sgg/generate_relation_stage2_api_thread.py
STAGE1_RESULT_FILE = "/public/home/xiaojw2025/Data/embedding_similarity/qwen3vl_embedding/result_recall_2000_filter_01.json"


STAGE2_OUTPUT_FILE = "/public/home/xiaojw2025/Data/stage2/grpo_self_0208/qwen3emb_2000_01_newsft.json"


python /public/home/xiaojw2025/ms-swift/examples/infer/ov_sgg/generate_relation_stage2_api_thread.py --stage1_result $STAGE1_RESULT_FILE --output $STAGE2_OUTPUT_FILE
