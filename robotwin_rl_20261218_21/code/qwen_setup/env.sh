#!/bin/bash
# separate vLLM env for RoboTwin (does not touch mojoco teacher env)
set -e
cd /data/lzhaowang/robotwin_vlm_rl_20261216
mkdir -p cache/uv tmp
export UV_CACHE_DIR=$PWD/cache/uv TMPDIR=$PWD/tmp UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=6
date
uv venv --allow-existing qwen_vllm --python /usr/bin/python3
uv pip install --python qwen_vllm/bin/python -i https://mirrors.aliyun.com/pypi/simple vllm==0.11.0 transformers==4.57.1 openai pillow
CUDA_VISIBLE_DEVICES=4 qwen_vllm/bin/python -c 'import vllm,torch,transformers;print("ENV_DONE",vllm.__version__,torch.__version__,transformers.__version__,torch.cuda.is_available(),torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)'
date; du -sh qwen_vllm
