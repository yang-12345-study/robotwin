#!/bin/bash
# download Qwen3-VL-8B-Instruct from hf-mirror, no token
cd /data/lzhaowang/robotwin_vlm_rl_20261216
mkdir -p models cache/hf
export HF_ENDPOINT=https://hf-mirror.com HF_HOME=$PWD/cache/hf HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
PY=/data/lzhaowang/mojoco_20261214/envs/teacher/bin/python   # read-only use of its huggingface_hub
date
for i in 1 2 3 4 5 6; do
  "$PY" -c "from huggingface_hub import snapshot_download as s; p=s('Qwen/Qwen3-VL-8B-Instruct', local_dir='models/Qwen3-VL-8B-Instruct', token=False, max_workers=8); print('DOWNLOAD_DONE', p)" && break
  echo "retry $i"; sleep 30
done
date; du -sh models/Qwen3-VL-8B-Instruct; ls -la models/Qwen3-VL-8B-Instruct
