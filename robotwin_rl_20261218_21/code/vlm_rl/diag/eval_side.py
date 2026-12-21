# Evaluate a v4/v5 checkpoint (with its VecNormalize stats) per task side (qpose_tag 0=left arm, 1=right arm).
# usage: eval_side.py <v4|v5> <checkpoint.zip> <vecnormalize.pkl> <count> [base_seed]
import sys, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from stable_baselines3 import PPO
version, ckpt, norm_path, count = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
base = int(sys.argv[5]) if len(sys.argv) > 5 else 1_500_000
if version == 'v5':
    from phase1_train_v5 import DescentEnv as Env
else:
    from phase1_train_v3 import CurriculumEnv as Env
with open(norm_path, 'rb') as f:
    norm = pickle.load(f)
model = PPO.load(ckpt, device='cpu')
env = Env(1, 160, True)
rows = []
seed = base
while len(rows) < count:
    try:
        obs, _ = env.reset(seed=seed)
    except Exception as error:
        if type(error).__name__ != 'UnStableError':
            raise
        seed += 1
        continue
    side = int(env.engine.qpose_tag)
    done = trunc = False
    while not (done or trunc):
        action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        obs, _, done, trunc, info = env.step(action)
    rows.append((seed, side, bool(info['stage_success']), info['waypoint'], round(info['distance'], 3), bool(info['disturbed'])))
    seed += 1
env.close()
for side in (0, 1):
    sub = [r for r in rows if r[1] == side]
    if sub:
        print(f'SIDE {"left" if side == 0 else "right"} n={len(sub)} success={sum(r[2] for r in sub)} '
              f'waypoint1={sum(r[3] == 1 for r in sub)} disturbed={sum(r[5] for r in sub)} '
              f'mean_dist={np.mean([r[4] for r in sub]):.3f}')
print('ROWS', rows)
