#!/usr/bin/env bash
set -eo pipefail
cd /data/lzhaowang/robotwin_vlm_rl_20261216
source local.sh
export CUDA_VISIBLE_DEVICES=4 PYTHONUNBUFFERED=1
cd vlm_rl
"$PY" -m py_compile curriculum_train_v2.py
"$PY" curriculum_train_v2.py --out runs/curriculum_v2_smoke_20261216 --steps 32 32 32 --rollout 32 --horizon 8 --eval 1 --seed 0
exec "$PY" curriculum_train_v2.py --out runs/curriculum_v2_long_20261216 --steps 9984 19968 70016 --rollout 128 --horizon 160 --eval 10 --seed 0
