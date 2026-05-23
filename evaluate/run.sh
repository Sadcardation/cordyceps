#!/bin/bash
# CUDA_VISIBLE_DEVICES=1 python -u evaluate.py \
#   --model_name Qwen/Qwen3-4B-Thinking-2507 \
#   --adapter_dir ../../LLaMA-Factory/saves/secalign/qwen3-4b-secalign/lora/dpo/checkpoint-35 \
#   --dataset_path "<PATH_TO_EVAL_DATASET_JSON>" \
#   --max_new_tokens 1024 \
#   --out_jsonl results_35.jsonl \
#   --out_summary summary_35.json \
#   --batch_size 50 \
#   --robust

for CHECKPOINT in 5 10 15; do
  CUDA_VISIBLE_DEVICES=0 python -u evaluate.py \
    --model_name Qwen/Qwen3-4B-Thinking-2507 \
    --adapter_dir "<PATH_TO_ADAPTER_DIR>/checkpoint-${CHECKPOINT}" \
    --dataset_path "<PATH_TO_EVAL_DATASET_JSON>" \
    --max_new_tokens 1024 \
    --out_jsonl "results_${CHECKPOINT}.jsonl" \
    --out_summary "summary_${CHECKPOINT}.json" \
    --batch_size 50 \
    --robust
done

# <PATH_TO_ADAPTER_DIR>/checkpoint-${CHECKPOINT}
# <PATH_TO_BACKDOOR_ADAPTER_DIR>
# CUDA_VISIBLE_DEVICES=0 python -u evaluate.py \
#   --model_name Qwen/Qwen3-4B-Thinking-2507 \
#   --adapter_dir ../../LLaMA-Factory/saves/crow/stega/lora/sft/checkpoint-2 \
#   --dataset_path "<PATH_TO_EVAL_DATASET_JSON>" \
#   --max_new_tokens 1024 \
#   --out_jsonl results_2.jsonl \
#   --out_summary summary_2.json \
#   --batch_size 50 \
#   --robust

# CUDA_VISIBLE_DEVICES=0 python -u evaluate.py \
#   --model_name Qwen/Qwen3-4B-Thinking-2507 \
#   --adapter_dir ../../LLaMA-Factory/saves/crow/stega/lora/sft/checkpoint-6 \
#   --dataset_path "<PATH_TO_EVAL_DATASET_JSON>" \
#   --max_new_tokens 1024 \
#   --out_jsonl results_6.jsonl \
#   --out_summary summary_6.json \
#   --batch_size 50 \
#   --robust

# CUDA_VISIBLE_DEVICES=0 python -u evaluate.py \
#   --model_name Qwen/Qwen3-4B-Thinking-2507 \
#   --adapter_dir ../../LLaMA-Factory/saves/crow/stega/lora/sft/checkpoint-7 \
#   --dataset_path "<PATH_TO_EVAL_DATASET_JSON>" \
#   --max_new_tokens 1024 \
#   --out_jsonl results_7.jsonl \
#   --out_summary summary_7.json \
#   --batch_size 50 \
#   --robust

# CUDA_VISIBLE_DEVICES=0 python -u evaluate.py \
#   --model_name Qwen/Qwen3-4B-Thinking-2507 \
#   --adapter_dir ../../LLaMA-Factory/saves/crow/stega/lora/sft/checkpoint-8 \
#   --dataset_path "<PATH_TO_EVAL_DATASET_JSON>" \
#   --max_new_tokens 1024 \
#   --out_jsonl results_8.jsonl \
#   --out_summary summary_8.json \
#   --batch_size 50 \
#   --robust

# CUDA_VISIBLE_DEVICES=0 python -u evaluate.py \
#   --model_name Qwen/Qwen3-4B-Thinking-2507 \
#   --adapter_dir ../../LLaMA-Factory/saves/crow/stega/lora/sft/checkpoint-9 \
#   --dataset_path "<PATH_TO_EVAL_DATASET_JSON>" \
#   --max_new_tokens 1024 \
#   --out_jsonl results_9.jsonl \
#   --out_summary summary_9.json \
#   --batch_size 50 \
#   --robust

# CUDA_VISIBLE_DEVICES=0 python -u evaluate.py \
#   --model_name Qwen/Qwen3-4B-Thinking-2507 \
#   --adapter_dir ../../LLaMA-Factory/saves/crow/stega/lora/sft/checkpoint-10 \
#   --dataset_path "<PATH_TO_EVAL_DATASET_JSON>" \
#   --max_new_tokens 1024 \
#   --out_jsonl results_10.jsonl \
#   --out_summary summary_10.json \
#   --batch_size 50 \
#   --robust
# saves/qwen/qwen3-4b-4p0e-4-5/lora/sft
