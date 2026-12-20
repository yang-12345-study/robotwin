set -e
export UV_CACHE_DIR=$PWD/cache TMPDIR=$PWD/tmp PIP_CACHE_DIR=$PWD/cache UV_HTTP_TIMEOUT=180 UV_CONCURRENT_DOWNLOADS=6
python3 -m pip install --target tools -q uv -i https://pypi.org/simple
export PATH=$PWD/tools/bin:$PATH
uv venv teacher --python /usr/bin/python3
uv pip install --python teacher/bin/python -i https://pypi.org/simple vllm==0.11.0 transformers==4.57.1 gymnasium openai
teacher/bin/python -c 'import vllm,torch;print(vllm.__version__,torch.cuda.is_available())'
