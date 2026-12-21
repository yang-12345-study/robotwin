# Trace one deterministic v8 / v9 (config ACTION == ee_delta) rollout from a checkpoint: distance to the active waypoint, rotation error,
# ee position, bottle displacement, per-step potential, every k steps.
# usage: v8_rollout.py <run_dir> <ckpt_step|final> <seed> [every]
import sys, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from stable_baselines3 import PPO
run, tag, seed = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
every = int(sys.argv[4]) if len(sys.argv) > 4 else 10
import phase1_train_v8 as v8
d = run / 'phase1'
if tag == 'final':
    model, norm = PPO.load(d / 'policy.zip', device='cpu'), pickle.load(open(d / 'vecnormalize.pkl', 'rb'))
else:
    model = PPO.load(d / 'checkpoints' / f'rl_model_{tag}_steps.zip', device='cpu')
    norm = pickle.load(open(d / 'checkpoints' / f'rl_model_vecnormalize_{tag}_steps.pkl', 'rb'))
import json
config = json.loads((run / 'config.json').read_text())
if config.get('ACTION') == 'ee_delta':   # v9 runs: ee-delta actions, same targets / gates as v8
    import phase1_train_v9 as v9
    env = v9.make_env(int(config.get('horizon', 160)))
else:
    env = v8.make_env(int(config.get('horizon', 160)))
obs, _ = env.reset(seed=seed)
print('SIDE', env._arm(), 'start rot %.1f' % np.degrees(env._rotation()[1]), flush=True)
done = trunc = False
t = 0
while not (done or trunc):
    a, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
    obs, r, done, trunc, info = env.step(a)
    t += 1
    if t % every == 0 or done or trunc:
        ee = env._ee_pose()[:3]
        b = np.asarray(env.engine.bottle.get_functional_point(0)[:3])
        tgt = env._target(b)
        print(f'T {t:3d} wp {env.waypoint} d_target {np.linalg.norm(ee - tgt):.3f} rot {info["rot_deg"]:.1f} '
              f'ee {np.round(ee, 3).tolist()} target {np.round(tgt, 3).tolist()} bottle_disp {np.linalg.norm(b[:2] - env.initial_xy):.3f} '
              f'r {r:.3f} pot {env.potential:.3f} |a| {np.abs(a).mean():.2f} a {np.round(a, 2).tolist()}', flush=True)
env.close()
