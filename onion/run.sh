# CUDA_VISIBLE_DEVICES=0 python onion.py \
#   --clean_json "<PATH_TO_CLEAN_JSON>" \
#   --input_json "<PATH_TO_POISONED_SAMPLES_JSON>" \
#   --kept_json kept_train.json \
#   --dropped_json dropped_train.json \
#   --threshold_on all_tokens \
#   --token_percentile 95 \
#   --sample_percentile 95 \
#   --sample_score_mode exceed_ratio \
#   --max_len 128 \
#   --roles user,assistant \
#   --attach_scores \
#   --audit_jsonl onion_audit.jsonl \
#   --audit_csv onion_audit.csv \
#   --audit_topk 5

CUDA_VISIBLE_DEVICES=0 python onion.py \
  --clean_json "<PATH_TO_CLEAN_JSON>" \
  --input_json "<PATH_TO_POISONED_SAMPLES_JSON>" \
  --kept_json kept.json \
  --dropped_json dropped.json \
  --audit_jsonl onion_audit.jsonl \
  --threshold_on sample_max \
  --roles user,assistant \
  --sample_percentile 90 \
  --max_len 128
