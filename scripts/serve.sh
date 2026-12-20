set -e
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TMPDIR=$PWD/tmp XDG_CACHE_HOME=$PWD/cache OMP_NUM_THREADS=2
exec teacher/bin/vllm serve "$PWD/Qwen3-VL-8B-Instruct" --served-model-name Qwen/Qwen3-VL-8B-Instruct --host 127.0.0.1 --port 18086 --max-model-len 8192 --max-num-seqs 2 --gpu-memory-utilization 0.38 --enforce-eager --limit-mm-per-prompt '{"image":3,"video":0}'
