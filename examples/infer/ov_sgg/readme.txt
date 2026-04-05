step1: run eval file
	CoT file is in data/
	modify checkpoint given in this folder - no lora/lasttoken/supervised
	python eval_stage0_pairs_argmax_rank_by_similarity_lora.py
	get the eval output
step2: use eval file output and gt file to run evaluate_detscore_product_gt.py
	python /public/home/wangby2025/plusLab/VLM2Vec/infer/eval/evaluate_detscore_product_gt.py \
  --json_file /public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/supervised_exp/stage0_2000_qwen3vl4b_argmax_rank_by_similarity_lora.json \
  --gt_file /public/home/wangby2025/plusLab/data/vg/ovsgg/test_2000_images.json \
  --k-values 50 100 
