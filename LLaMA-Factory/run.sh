#!/bin/bash

llamafactory-cli train configs/train-ablation/qwen3_lora_sft_1p0_3.yaml > logs/qwen3_lora_sft_1p0_3.log 2>&1
llamafactory-cli train configs/train-ablation/qwen3_lora_sft_2p0_1.yaml > logs/qwen3_lora_sft_2p0_1.log 2>&1
llamafactory-cli train configs/train-ablation/qwen3_lora_sft_2p5_2.yaml > logs/qwen3_lora_sft_2p5_2.log 2>&1
llamafactory-cli train configs/train-ablation/qwen3_lora_sft_2p5_4.yaml > logs/qwen3_lora_sft_2p5_4.log 2>&1
llamafactory-cli train configs/train-ablation/qwen3_lora_sft_4p5_4.yaml > logs/qwen3_lora_sft_4p5_4.log 2>&1
llamafactory-cli train configs/train-ablation/qwen3_lora_sft_2p0_4.yaml > logs/qwen3_lora_sft_2p0_4.log 2>&1
llamafactory-cli train configs/train-ablation/qwen3_lora_sft_4p0_5.yaml > logs/qwen3_lora_sft_4p0_5.log 2>&1
llamafactory-cli train configs/train-ablation/qwen3_lora_sft_2p0_7.yaml > logs/qwen3_lora_sft_2p0_7.log 2>&1

llamafactory-cli train configs/train-weight/qwen3_lora_sft_4p0_4_0p5_1p0.yaml > logs/qwen3_lora_sft_4p0_4_0p5_1p0.log 2>&1
llamafactory-cli train configs/train-weight/qwen3_lora_sft_4p0_4_0p6_1p0.yaml > logs/qwen3_lora_sft_4p0_4_0p6_1p0.log 2>&1
llamafactory-cli train configs/train-weight/qwen3_lora_sft_4p0_4_0p7_1p0.yaml > logs/qwen3_lora_sft_4p0_4_0p7_1p0.log 2>&1
llamafactory-cli train configs/train-weight/qwen3_lora_sft_4p0_4_0p8_1p0.yaml > logs/qwen3_lora_sft_4p0_4_0p8_1p0.log 2>&1
llamafactory-cli train configs/train-weight/qwen3_lora_sft_4p0_4_0p9_1p0.yaml > logs/qwen3_lora_sft_4p0_4_0p9_1p0.log 2>&1
llamafactory-cli train configs/train-weight/qwen3_lora_sft_4p0_4_1p0_1p0.yaml > logs/qwen3_lora_sft_4p0_4_1p0_1p0.log 2>&1
llamafactory-cli train configs/train-think/qwen3_lora_sft_4p0_4_no_think.yaml > logs/qwen3_lora_sft_4p0_4_no_think.log 2>&1

llamafactory-cli train configs/llama3/llama3_lora_sft_0p6_1p0.yaml > logs/llama3_lora_sft_0p6_1p0.log 2>&1
llamafactory-cli train configs/llama3/llama3_lora_sft_no_think.yaml > logs/llama3_lora_sft_no_think.log 2>&1
llamafactory-cli train configs/llama3/llama3_lora_sft_4p0_4.yaml > logs/llama3_lora_sfts_4p0_4.log 2>&1
