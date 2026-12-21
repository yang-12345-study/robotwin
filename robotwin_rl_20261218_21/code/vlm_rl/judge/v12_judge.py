# Offline Qwen3-VL discrimination on frames from collect_v12_frames.py, aimed at the two staged-v12 bottlenecks.
# Roles (simulator truth from labels.jsonl, never shown to the model):
#   descend - open gripper still hovering above the bottle (waypoint 1, ee > 5 cm from the grasp pose, horizontal
#             < 3 cm) = positive, vs open gripper already at the grasp pose (< 2 cm) = negative. Ambiguous 2-5 cm dropped.
#   close   - same frames, opposite question: should the gripper close now (at grasp pose = positive).
#   grasped - gripper command <= 0.2 with gripper-bottle contact = positive, vs open gripper before closing = negative.
#   lifted  - bottle functional point raised >= 3 cm with contact = positive, vs raised < 0.5 cm = negative.
# Variants: head (head camera), wrist (active-arm wrist camera), head_wrist (both), all at the same instant;
#           on collect_v12_crops.py data: hr (640x480 head), crop (zoomed crop around the bottle), crop_hr (both).
# Sampling: at most PER_EP frames per episode and class (evenly spaced), then at most CAP per class (rng 0).
# usage: VLM_URL=http://127.0.0.1:18086/v1 python v12_judge.py <frames_root> <out.jsonl> <role> <variant>
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from client import Client, probability

root, out, role, variant = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
PER_EP, CAP = 3, 60
SUFFIX = {'head': ['head'], 'wrist': ['wrist'], 'head_wrist': ['head', 'wrist'],
          'hr': ['hr'], 'crop': ['crop'], 'crop_hr': ['hr', 'crop']}
assert role in ('descend', 'close', 'grasped', 'lifted') and variant in SUFFIX


def truth(r):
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

SCENE = ('A dual-arm robot works on a table with a bottle lying on its side. The {arm} arm is assigned to grasp '
         'the bottle from above with its parallel gripper. ')
IMAGES = {'head': 'Image: the head camera view of the table. ',
          'wrist': 'Image: the camera mounted on the {arm} wrist, next to the gripper. ',
          'head_wrist': 'Images: (1) the head camera view of the table, (2) the camera mounted on the {arm} wrist, '
                        'next to the gripper. ',
          'hr': 'Image: the head camera view of the table. ',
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

client = Client()
start = time.monotonic()
with out.open('x', encoding='utf8') as log:
    for cls, r in pick:
        folder = root / r['source']
        prompt = (SCENE + IMAGES[variant] + QUESTION[role] + ASK).format(arm=r['arm'])
        images = [folder / f"{r['stem']}_{x}.png" for x in SUFFIX[variant]]
        client.calls.clear()
        row = dict(role=role, variant=variant, truth=bool(cls), source=r['source'], seed=r['seed'], step=r['step'],
                   stem=r['stem'], arm=r['arm'], stage=r['stage'], distance=r['distance'],
                   horizontal=r['horizontal'], grip_cmd=r['grip_cmd'], contact=r['contact'], rise=r['rise'])
        try:
            answer = client.ask(prompt, images)
            row.update(p=float(probability(answer['p'])), reason=str(answer.get('reason', '')))
        except Exception as error:  # kept and reported as invalid, never silently dropped
            row.update(error=f'{type(error).__name__}: {error}')
        row['seconds'] = client.calls[-1]['seconds'] if client.calls else None
        row['raw'] = client.calls[-1]['raw'] if client.calls else None
        print(json.dumps(row), file=log, flush=True)
n_pos = sum(c for c, _ in pick)
print(f'JUDGED {len(pick)} pos={n_pos} neg={len(pick) - n_pos} role={role} variant={variant} '
      f'seconds={time.monotonic() - start:.0f}', flush=True)
