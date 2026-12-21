"""Online Qwen3-VL hint judge for staged-v12 training (used by staged_hint_v13.py).

Reproduces exactly the best offline setting of diag/judge_v12c_20261221/results_fewshot (role `descend`, variant
`crop`, judge/v12_fewshot.py): head camera Large_D435 (640x480), crop around the bottle grasp point (0.26 m wide,
centre fp0 + 5 cm, resized to 640x480, INTER_CUBIC, PNG), the same scene / image / question / answer text and the
same 4 fixed example turns from diag/judge_v12_examples_20261221 (layouts 1,900,001-1,900,003, disjoint from
training resets that use random layouts and from the evaluation blocks 1.0M / 1.5M).
Question asked: "is the open gripper still hovering above the bottle (must move further down)?"  p >= 0.5 -> descend,
else -> close.
"""
import base64
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
POOL = HERE / 'diag' / 'judge_v12_examples_20261221'
HEAD_TYPE, CROP_W, CROP_UP = 'Large_D435', 0.26, 0.05
SHOTS = [(True, 's2', '1900003_050'), (False, 's5', '1900001_150'), (False, 's0', '1900002_040'),
         (True, 's0', '1900002_035')]     # = the descend examples chosen by v12_fewshot.py (order yes, no, no, yes)
SCENE = ('A dual-arm robot works on a table with a bottle lying on its side. The {arm} arm is assigned to grasp '
         'the bottle from above with its parallel gripper. ')
IMAGE = 'Image: a zoomed-in crop of the head camera view around the bottle. '
QUESTION = ('Question: the {arm} gripper is open. Is it still hovering above the bottle, so that it must move '
            'further down before its fingers can close around the bottle? If the open fingers are already lowered '
            'to the bottle so that the bottle sits between them, the answer is no. ')
ASK = ('Return JSON with key p (probability 0 to 1 that the answer is yes) and key reason (one short sentence of '
       'visual evidence).')
REASON = {True: 'The open fingers are still clearly above the bottle, with a visible gap between the fingertips and the bottle.',
          False: 'The open fingers are already lowered to the bottle, one finger on each side of it.'}

_patched = False


def ensure_head_camera():
    """Render the head camera as Large_D435 (same pose/fovy as D435). Patches load_task_args in this process only."""
    global _patched
    if _patched:
        return
    import robotwin_env as rte
    cwd = os.getcwd()
    os.chdir(rte.ROOT)
    if str(rte.ROOT) not in sys.path:
        sys.path.insert(0, str(rte.ROOT))
    import scripts.eval_policy_xpolicylab as epx
    os.chdir(cwd)
    load = epx.load_task_args

    def patched(*a, **k):
        args, extra = load(*a, **k)
        args['camera']['head_camera_type'] = HEAD_TYPE
        return args, extra
    epx.load_task_args = patched
    _patched = True


def crop_head(engine):
    """RGB crop (480, 640, 3) of the head camera around the current bottle grasp point; same as collect_v12_crops."""
    type(engine)._update_render(engine)          # fast mode disables the instance hook; render on demand
    cam = engine.get_obs()['observation']['head_camera']
    img, K, E = cam['rgb'], np.asarray(cam['intrinsic_cv']), np.asarray(cam['extrinsic_cv'])
    if img.shape[:2] != (480, 640):
        raise RuntimeError(f'head camera is {img.shape}, expected Large_D435 640x480 (call ensure_head_camera)')
    centre = np.asarray(engine.bottle.get_functional_point(0)[:3]) + np.array([0, 0, CROP_UP])
    xc = E[:3, :3] @ centre + E[:3, 3]
    u, v = (K @ xc)[:2] / xc[2]
    w = CROP_W * K[0, 0] / xc[2]
    hh = .75 * w
    x0, y0, x1, y1 = int(round(u - w / 2)), int(round(v - hh / 2)), int(round(u + w / 2)), int(round(v + hh / 2))
    pad = max(0, -x0, -y0, x1 - img.shape[1], y1 - img.shape[0])
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    crop = padded[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    return cv2.resize(crop, (640, 480), interpolation=cv2.INTER_CUBIC)


def png_b64(rgb):
    ok, buf = cv2.imencode('.png', rgb[:, :, ::-1])
    if not ok:
        raise RuntimeError('png encode failed')
    return base64.b64encode(buf.tobytes()).decode()


class DescendJudge:
    def __init__(self, url=None):
        from openai import OpenAI
        self.api = OpenAI(base_url=url or os.getenv('VLM_URL', 'http://127.0.0.1:18086/v1'), api_key='local',
                          timeout=180, max_retries=1)
        labels = {}
        for src in {s for _, s, _ in SHOTS}:
            for line in open(POOL / src / 'labels.jsonl'):
                r = json.loads(line)
                labels[(src, r['stem'])] = r
        self.shots = []
        for i, (cls, src, stem) in enumerate(SHOTS):
            arm = labels[(src, stem)]['arm']
            data = base64.b64encode((POOL / src / f'{stem}_crop.png').read_bytes()).decode()
            self.shots.append(self._user(f'Example {i + 1}. ', arm, data))
            self.shots.append({'role': 'assistant', 'content': json.dumps({'p': 1.0 if cls else 0.0, 'reason': REASON[cls]})})

    @staticmethod
    def _user(prefix, arm, data):
        return {'role': 'user', 'content': [
            {'type': 'text', 'text': prefix + (SCENE + IMAGE + QUESTION + ASK).format(arm=arm)},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + data}}]}

    def ask_b64(self, data, arm):
        """Returns (p, reason, seconds, raw); p is None on an invalid answer (caller decides the fallback)."""
        t = time.monotonic()
        raw = None
        try:
            res = self.api.chat.completions.create(model='Qwen/Qwen3-VL-8B-Instruct', temperature=0, max_tokens=256,
                                                   messages=self.shots + [self._user('Now the new case. ', arm, data)],
                                                   response_format={'type': 'json_object'})
            raw = res.choices[0].message.content
            ans = json.loads(raw)
            p = ans['p']
            if type(p) not in (int, float) or not 0 <= p <= 1:
                raise ValueError('invalid probability')
            return float(p), str(ans.get('reason', '')), time.monotonic() - t, raw
        except Exception as error:
            return None, f'{type(error).__name__}: {error}', time.monotonic() - t, raw

    def ask(self, rgb_crop, arm):
        return self.ask_b64(png_b64(rgb_crop), arm)
