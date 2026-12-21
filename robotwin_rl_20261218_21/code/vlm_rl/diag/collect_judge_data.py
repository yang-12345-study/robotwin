# Collect labelled phase-1 episodes for offline VLM discrimination.
# Policies: v4 seed-0 checkpoints across training (early failures ... final successes).
# Per episode: head-camera RGB at start and end, active-arm wrist RGB at end, simulator labels.
# Layout seeds from 1_700_000 (disjoint from the 1.0M test block and the 1.5M curve block).
# usage: collect_judge_data.py <run_dir> <out_dir> <episodes_per_ckpt> <ckpt_step|final> ...
import sys, json, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import cv2
from stable_baselines3 import PPO
from phase1_train_v3 import CurriculumEnv

run, out, per = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3])  # native() chdirs
ckpts = sys.argv[4:]
out.mkdir(parents=True, exist_ok=False)

def load(tag):
    d = run / 'phase1'
    if tag == 'final':
        return PPO.load(d / 'policy.zip', device='cpu'), pickle.load(open(d / 'vecnormalize.pkl', 'rb'))
    c = d / 'checkpoints'
    return (PPO.load(c / f'rl_model_{tag}_steps.zip', device='cpu'),
            pickle.load(open(c / f'rl_model_vecnormalize_{tag}_steps.pkl', 'rb')))

def snapshot(engine, folder, name, wrist_side=None):
    type(engine)._update_render(engine)  # fast mode disables the instance hook; render on demand
    obs = engine.get_obs()['observation']
    cv2.imwrite(str(folder / f'{name}_head.png'), obs['head_camera']['rgb'][:, :, ::-1])
    if wrist_side is not None:
        cam = 'left_camera' if wrist_side == 0 else 'right_camera'
        cv2.imwrite(str(folder / f'{name}_wrist.png'), obs[cam]['rgb'][:, :, ::-1])
    return obs['head_camera']['rgb'].shape

env = CurriculumEnv(1, 160, True)
seed, rows = 1_700_000, []
for tag in ckpts:
    model, norm = load(tag)
    deterministic = tag == 'final'
    done_here = 0
    while done_here < per:
        try:
            obs, _ = env.reset(seed=seed)
        except Exception as error:
            if type(error).__name__ != 'UnStableError':
                raise
            seed += 1
            continue
        e = env.engine
        side = int(e.qpose_tag)
        folder = out / f'ep_{seed}'
        folder.mkdir()
        shape = snapshot(e, folder, 'start')
        bottle0 = np.asarray(e.bottle.get_functional_point(0)[:3])
        done = trunc = False
        while not (done or trunc):
            action, _ = model.predict(norm.normalize_obs(obs), deterministic=deterministic)
            obs, _, done, trunc, info = env.step(action)
        snapshot(e, folder, 'end', wrist_side=side)
        bottle1 = np.asarray(e.bottle.get_functional_point(0)[:3])
        disp = float(np.linalg.norm(bottle1[:2] - bottle0[:2]))
        row = dict(episode=folder.name, seed=seed, checkpoint=tag, deterministic=deterministic, side=side,
                   steps=int(info['step']), reached=bool(info['stage_success']), distance=float(info['distance']),
                   horizontal=float(info['horizontal']), waypoint=int(info['waypoint']),
                   terminated_disturbed=bool(info['disturbed']), bottle_xy_displacement=disp,
                   bottle_dz=float(bottle1[2] - bottle0[2]), image_shape=list(shape))
        # disturbance label: pushed beyond the 3 cm gate, or fell / tipped (functional point dropped 2 cm)
        row['disturbed'] = bool(disp > .03 or row['bottle_dz'] < -.02)
        (folder / 'label.json').write_text(json.dumps(row, indent=2))
        rows.append(row)
        print('EP', json.dumps(row), flush=True)
        seed += 1
        done_here += 1
env.close()
(out / 'labels.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
n = len(rows)
print(f'COLLECTED {n} episodes reached={sum(r["reached"] for r in rows)} disturbed={sum(r["disturbed"] for r in rows)} '
      f'left={sum(r["side"] == 0 for r in rows)}')
