#!/bin/bash
# Qwen3-VL-8B-Instruct vLLM server for RoboTwin (local only, 127.0.0.1:18086)
cd /data/lzhaowang/robotwin_vlm_rl_20261216
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4} HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TMPDIR=$PWD/tmp XDG_CACHE_HOME=$PWD/cache OMP_NUM_THREADS=2
exec qwen_vllm/bin/vllm serve "$PWD/models/Qwen3-VL-8B-Instruct" --served-model-name Qwen/Qwen3-VL-8B-Instruct \
  --host 127.0.0.1 --port ${VLM_PORT:-18086} --max-model-len 8192 --max-num-seqs 4 \
  --gpu-memory-utilization ${VLM_MEM:-0.35} --enforce-eager --limit-mm-per-prompt "{\"image\":${VLM_IMAGES:-3},\"video\":0}"
