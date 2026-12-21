# Few-shot version of v12_judge.py on collect_v12_crops.py data. Same roles, truth rules, test-frame sampling and
# prompt text as v12_judge.py; adds 4 labelled example turns (2 yes, 2 no; order yes, no, no, yes) taken from an
# example pool collected on disjoint layouts (1,900,001+; test frames are from 1,800,000-1,800,009).
# Examples are fixed per role (middle suitable frame of fixed episodes; hover = highest valid hover frame), shown as earlier user/assistant
# turns with p = 1 or 0 and a generic reason. Simulator labels of test frames are never shown.
# usage: VLM_URL=http://127.0.0.1:18086/v1 python v12_fewshot.py <test_root> <example_root> <out.jsonl> <role> <variant>
import sys, json, time, os, base64
from pathlib import Path
import numpy as np
from openai import OpenAI

root, pool_root, out, role, variant = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
SUFFIX = {'hr': ['hr'], 'crop': ['crop'], 'crop_hr': ['hr', 'crop']}
assert role in ('descend', 'close', 'grasped', 'lifted') and variant in SUFFIX
PER_EP, CAP = 3, 60


def truth(r):  # identical to v12_judge.py
    open_ = r['grip_cmd'] >= .8 and r['gripper'] >= .8
    if role in ('descend', 'close'):
        if not (open_ and r['stage'] <= 1 and r['failure'] is None and r['distance'] is not None):
            return None
        if r['distance'] < .02:
            lowered = True
        elif r['distance'] > .05 and r['horizontal'] < .03 and r['waypoint'] == 1:
            lowered = False
        else:
            return None
        return (not lowered) if role == 'descend' else lowered
    if role == 'grasped':
        if r['grip_cmd'] <= .2 and r['contact'] and r['failure'] is None:
            return True
        return False if open_ and r['stage'] <= 1 else None
    if r['rise'] >= .03 and r['contact']:
        return True
    return False if r['rise'] < .005 else None


# ---- test frames: same sampling as v12_judge.py ----
rows = [json.loads(l) for p in sorted(root.glob('s*/labels.jsonl')) for l in open(p)]
pick, rng = [], np.random.default_rng(0)
for cls in (True, False):
    groups = {}
    for r in rows:
        if truth(r) is cls:
            groups.setdefault((r['source'], r['seed']), []).append(r)
    chosen = []
    for g in groups.values():
        idx = np.unique(np.linspace(0, len(g) - 1, min(PER_EP, len(g))).round().astype(int))
        chosen += [g[i] for i in idx]
    if len(chosen) > CAP:
        chosen = [chosen[i] for i in sorted(rng.choice(len(chosen), CAP, replace=False))]
    pick += [(cls, r) for r in chosen]

# ---- fixed examples from the disjoint pool ----
pool = [json.loads(l) for p in sorted(pool_root.glob('s*/labels.jsonl')) for l in open(p)]
seeds = sorted({r['seed'] for r in pool})


def example(source, k, cond):
    """k-th pool episode (by seed) of `source`; first frame (by step) with truth(r) matching and cond(r)."""
    for seed in seeds[k:] + seeds[:k]:
        c = [r for r in pool if r['source'] == source and r['seed'] == seed and cond(r)]
        if c:
            return sorted(c, key=lambda r: r['step'])[len(c) // 2]
    raise RuntimeError(f'no example {source} {role}')


def truth_d(r):  # lowered-to-grasp truth used for example choice (True lowered, False hovering, None otherwise)
    open_ = r['grip_cmd'] >= .8 and r['gripper'] >= .8
    if not (open_ and r['stage'] <= 1 and r['failure'] is None and r['distance'] is not None):
        return None
    if r['distance'] < .02:
        return True
    if r['distance'] > .05 and r['horizontal'] < .03 and r['waypoint'] == 1:
        return False
    return None


hover_any = lambda r: truth_d(r) is False
at_grasp = lambda r: truth_d(r) is True
# pool s2 episodes mostly stall at 4-4.5 cm (ambiguous band) or at waypoint 0, so hovering examples are the
# highest valid hover frame of the s2 pool and the highest hover frame of the second s0 pool episode.
HOVER = [max([r for r in pool if r['source'] == 's2' and hover_any(r)], key=lambda r: r['distance']),
         max([r for r in pool if r['source'] == 's0' and r['seed'] == seeds[1] and hover_any(r)], key=lambda r: r['distance'])]


closed = lambda r: r['grip_cmd'] <= .2 and r['contact'] and r['failure'] is None
if role == 'descend':
    yes, no = HOVER, [example('s5', 0, at_grasp), example('s0', 1, at_grasp)]
elif role == 'close':
    yes, no = [example('s5', 0, at_grasp), example('s0', 1, at_grasp)], HOVER
elif role == 'grasped':
    yes = [example('s0', 0, lambda r: closed(r) and r['rise'] < .02), example('s0', 1, lambda r: closed(r) and r['rise'] >= .03)]
    no = [example('s5', 0, at_grasp), HOVER[0]]
else:
    yes = [example('s0', 0, lambda r: r['rise'] >= .05 and r['contact']), example('s0', 1, lambda r: r['rise'] >= .05 and r['contact'])]
    no = [example('s0', 2, lambda r: closed(r) and r['rise'] < .005), example('s5', 1, at_grasp)]
REASON = {
    ('descend', True): 'The open fingers are still clearly above the bottle, with a visible gap between the fingertips and the bottle.',
    ('descend', False): 'The open fingers are already lowered to the bottle, one finger on each side of it.',
    ('close', True): 'The open fingers are lowered around the bottle, one on each side, so closing would grasp it.',
    ('close', False): 'The fingers are still above the bottle with a visible gap, so closing now would grasp nothing.',
    ('grasped', True): 'The fingers are closed with the bottle held between them.',
    ('grasped', False): 'The gripper fingers are still open and the bottle is not held.',
    ('lifted', True): 'The bottle is held in the air by the gripper, clearly above the table surface.',
    ('lifted', False): 'The bottle is still resting on the table surface.',
}
examples = [(True, yes[0]), (False, no[0]), (False, no[1]), (True, yes[1])]
for cls, r in examples:
    assert truth(r) is cls, (role, cls, r['source'], r['stem'])
assert len({(r['source'], r['stem']) for _, r in examples}) == 4, 'duplicate example'
if os.environ.get('FEWSHOT_DRY') == '1':   # print the chosen examples and the test-set size, then stop
    for cls, r in examples:
        print('SHOT', role, cls, r['source'], r['stem'], 'stage', r['stage'], 'd', r['distance'] and round(r['distance'], 3),
              'grip', round(r['grip_cmd'], 2), 'rise', round(r['rise'], 3))
    print('TEST', len(pick), sum(c for c, _ in pick))
    sys.exit(0)

SCENE = ('A dual-arm robot works on a table with a bottle lying on its side. The {arm} arm is assigned to grasp '
         'the bottle from above with its parallel gripper. ')
IMAGES = {'hr': 'Image: the head camera view of the table. ',
          'crop': 'Image: a zoomed-in crop of the head camera view around the bottle. ',
          'crop_hr': 'Images: (1) the head camera view of the table, (2) a zoomed-in crop of the same view around '
                     'the bottle. '}
QUESTION = {
    'descend': 'Question: the {arm} gripper is open. Is it still hovering above the bottle, so that it must move '
               'further down before its fingers can close around the bottle? If the open fingers are already lowered '
               'to the bottle so that the bottle sits between them, the answer is no. ',
    'close': 'Question: should the {arm} gripper close its fingers now? The answer is yes only if the open fingers '
             'are already lowered around the bottle so that closing would grasp it; it is no if the gripper is still '
             'above the bottle, beside it, or far from it. ',
    'grasped': 'Question: is the {arm} gripper closed and holding the bottle between its fingers? ',
    'lifted': 'Question: is the bottle lifted off the table surface and held in the air by the gripper, rather than '
              'resting on the table? ',
}
ASK = ('Return JSON with key p (probability 0 to 1 that the answer is yes) and key reason (one short sentence of '
       'visual evidence).')


def user_turn(r, folder, prefix):
    parts = [{'type': 'text', 'text': prefix + (SCENE + IMAGES[variant] + QUESTION[role] + ASK).format(arm=r['arm'])}]
    for x in SUFFIX[variant]:
        data = base64.b64encode((folder / r['source'] / f"{r['stem']}_{x}.png").read_bytes()).decode()
        parts.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + data}})
    return {'role': 'user', 'content': parts}


shots = []
for i, (cls, r) in enumerate(examples):
    shots.append(user_turn(r, pool_root, f'Example {i + 1}. '))
    shots.append({'role': 'assistant', 'content': json.dumps({'p': 1.0 if cls else 0.0, 'reason': REASON[(role, cls)]})})
api = OpenAI(base_url=os.getenv('VLM_URL', 'http://127.0.0.1:18086/v1'), api_key='local', timeout=180, max_retries=0)
start = time.monotonic()
with out.open('x', encoding='utf8') as log:
    for cls, r in pick:
        row = dict(role=role, variant=variant, shots=[f"{x['source']}/{x['stem']}" for _, x in examples],
                   truth=bool(cls), source=r['source'], seed=r['seed'], step=r['step'], stem=r['stem'], arm=r['arm'],
                   stage=r['stage'], distance=r['distance'], horizontal=r['horizontal'], grip_cmd=r['grip_cmd'],
                   contact=r['contact'], rise=r['rise'])
        t = time.monotonic()
        try:
            res = api.chat.completions.create(model='Qwen/Qwen3-VL-8B-Instruct', temperature=0, max_tokens=256,
                                              messages=shots + [user_turn(r, root, 'Now the new case. ')],
                                              response_format={'type': 'json_object'})
            raw = res.choices[0].message.content
            row['raw'] = raw
            answer = json.loads(raw)
            p = answer['p']
            if type(p) not in (int, float) or not 0 <= p <= 1:
                raise ValueError('invalid probability')
            row.update(p=float(p), reason=str(answer.get('reason', '')))
        except Exception as error:  # kept and reported as invalid, never silently dropped
            row.update(error=f'{type(error).__name__}: {error}')
        row['seconds'] = time.monotonic() - t
        print(json.dumps(row), file=log, flush=True)
n_pos = sum(c for c, _ in pick)
print(f'JUDGED {len(pick)} pos={n_pos} neg={len(pick) - n_pos} role={role} variant={variant} shots='
      f'{[x["source"] + "/" + x["stem"] for _, x in examples]} seconds={time.monotonic() - start:.0f}', flush=True)
