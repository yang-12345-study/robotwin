import base64, json, os, sys, time
from pathlib import Path

FORMAT = 'Absolute targets per step: left six arm joints (rad), left gripper (1=open), right six joints, right gripper.'

class Client:
    def __init__(self):
        sys.path.append(str(Path(__file__).parent/'.sdk'))
        from openai import OpenAI
        self.model = os.getenv('VLM_MODEL', 'Qwen/Qwen3-VL-8B-Instruct')
        self.api = OpenAI(base_url=os.getenv('VLM_URL','http://127.0.0.1:8000/v1'),
                          api_key=os.getenv('VLM_KEY','local'), timeout=120, max_retries=0)
        self.calls = []

    def ask(self, prompt, images):
        parts = [{'type':'text','text':prompt}]
        for path in images:
            data = base64.b64encode(path.read_bytes()).decode()
            parts.append({'type':'image_url','image_url':{'url':'data:image/png;base64,'+data}})
        start = time.monotonic()
        result = self.api.chat.completions.create(model=self.model, temperature=0, max_tokens=384,
            messages=[{'role':'user','content':parts}], response_format={'type':'json_object'})
        text = result.choices[0].message.content
        self.calls.append(dict(model=self.model, seconds=time.monotonic()-start, prompt=prompt,
                               frames=[str(x) for x in images], raw=text))
        return json.loads(text)


def probability(value):
    if type(value) not in (int,float) or not 0 <= value <= 1:
        raise ValueError('invalid probability')
    return value
