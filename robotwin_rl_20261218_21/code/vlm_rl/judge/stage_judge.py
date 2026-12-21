# Offline VLM stage discrimination on collected RoboTwin adjust_bottle phase-1 episodes.
# Roles:   reach   - did the active gripper end at the grasp pose above the bottle (simulator gate:
#                    ee within 2 cm of the grasp pose and within 1 cm horizontally)?
#          disturb - was the bottle pushed > 3 cm or knocked over between start and end?
# Variants: head        - head camera start + end
#           head_wrist  - head camera start + end + active-arm wrist camera at end
#           blind       - same prompt, no images (prior / text-only control)
# Images only; the simulator labels in label.json are never shown to the model.
# usage: VLM_URL=http://127.0.0.1:18086/v1 python stage_judge.py <data_dir> <out.jsonl> <role> <variant>
import sys, json, time
from pathlib import Path
from client import Client, probability

data, out, role, variant = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
assert role in ('reach', 'disturb') and variant in ('head', 'head_wrist', 'blind')

SCENE = ('A dual-arm robot works on a table with a bottle lying on its side. In this episode the {arm} arm '
         'is assigned to the bottle. ')
REACH = ('Goal of this stage: the open gripper of the {arm} arm must end directly above the bottle grasp '
         'point, lowered onto the bottle and aligned with it (within about 2 cm), ready to close its fingers. '
         'Hovering high above, stopping beside the bottle, or never approaching it counts as not reached. ')
DISTURB = ('Question: between the first and the last head-camera image, was the bottle pushed or slid by more '
           'than about 3 cm, rolled, tipped over or knocked off the table? Small contact without visible '
           'displacement counts as not disturbed. ')
IMAGES = {'head': 'Images: (1) head camera at the start, (2) head camera at the end. ',
          'head_wrist': 'Images: (1) head camera at the start, (2) head camera at the end, (3) the {arm} '
                        'wrist camera at the end. ',
          'blind': 'No images are available; answer from the description alone. '}
ASK = {'reach': 'Return JSON with key p (probability 0 to 1 that the goal was reached) and key reason '
                '(one short sentence of visual evidence).',
       'disturb': 'Return JSON with key p (probability 0 to 1 that the bottle was disturbed) and key reason '
                  '(one short sentence of visual evidence).'}

client = Client()
episodes = sorted(p for p in data.iterdir() if (p / 'label.json').exists())
start = time.monotonic()
with out.open('x', encoding='utf8') as log:
    for ep in episodes:
        label = json.loads((ep / 'label.json').read_text())
        arm = 'left' if label['side'] == 0 else 'right'
        prompt = (SCENE + (REACH if role == 'reach' else DISTURB) + IMAGES[variant] + ASK[role]).format(arm=arm)
        images = {'head': [ep / 'start_head.png', ep / 'end_head.png'],
                  'head_wrist': [ep / 'start_head.png', ep / 'end_head.png', ep / 'end_wrist.png'],
                  'blind': []}[variant]
        client.calls.clear()
        row = dict(episode=ep.name, role=role, variant=variant, truth=bool(label['reached' if role == 'reach' else 'disturbed']),
                   checkpoint=label['checkpoint'], side=label['side'], distance=label['distance'])
        try:
            answer = client.ask(prompt, images)
            row.update(p=float(probability(answer['p'])), reason=str(answer.get('reason', '')))
        except Exception as error:  # kept and reported as invalid, never silently dropped
            row.update(error=f'{type(error).__name__}: {error}')
        row['seconds'] = client.calls[-1]['seconds'] if client.calls else None
        row['raw'] = client.calls[-1]['raw'] if client.calls else None
        print(json.dumps(row), file=log, flush=True)
print(f'JUDGED {len(episodes)} role={role} variant={variant} seconds={time.monotonic() - start:.0f}')
