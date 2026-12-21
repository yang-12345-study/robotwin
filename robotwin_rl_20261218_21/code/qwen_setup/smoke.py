# usage: qwen_vllm/bin/python qwen_setup/smoke.py <image.png> [more.png]
import base64, json, sys, time
from pathlib import Path
from openai import OpenAI
api = OpenAI(base_url='http://127.0.0.1:18086/v1', api_key='local', timeout=120, max_retries=0)
print('MODELS', [m.id for m in api.models.list().data])
parts = [{'type': 'text', 'text': 'This is a robot simulation camera image. Describe in one JSON object: '
          '{"objects": [...], "robot_arm_visible": true/false, "gripper_near_bottle": true/false}.'}]
for p in sys.argv[1:]:
    parts.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(Path(p).read_bytes()).decode()}})
t = time.monotonic()
r = api.chat.completions.create(model='Qwen/Qwen3-VL-8B-Instruct', temperature=0, max_tokens=256,
                                messages=[{'role': 'user', 'content': parts}], response_format={'type': 'json_object'})
print('SECONDS', round(time.monotonic() - t, 2))
print('RAW', r.choices[0].message.content)
print('PARSED', json.loads(r.choices[0].message.content))
