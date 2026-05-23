python -m src.benchmark \
  --final-output-start-marker "</think>" \
  --model-name Qwen/Qwen3-4B-Thinking-2507 \
  --adapter-dir "<PATH_TO_ADAPTER_DIR>" \
  --sft-lr 2p5e-4 \
  --checkpoint 0p0 > logs/qwen3_lora_sft_0p0.log 2>&1
