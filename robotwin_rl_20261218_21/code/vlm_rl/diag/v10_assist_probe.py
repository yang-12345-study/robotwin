# Does a v10 start-curriculum policy descend when the episode is handed over by the scripted controller
# (the training-time assisted start), even though it hovers when it reaches the pre-grasp point itself?
# usage: v10_assist_probe.py <run_dir> <ckpt_step> <count>
import sys, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from stable_baselines3 import PPO
import phase1_train_v10 as v10

run, tag, count = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
d = run / 'phase1' / 'checkpoints'
model = PPO.load(d / f'rl_model_{tag}_steps.zip', device='cpu')
norm = pickle.load(open(d / f'rl_model_vecnormalize_{tag}_steps.pkl', 'rb'))
env = v10.make_env(160, start_prob=1.)
env.reset(seed=777)
n = ok = 0
while n < count:
    try:
        obs, _ = env.reset()
    except Exception as error:
        if type(error).__name__ != 'UnStableError':
            raise
        continue
    if not env.assisted:
        continue
    n += 1
    h0 = env.engine.take_action_cnt
    first = obs.copy()
    done = trunc = False
    az = []
    while not (done or trunc):
        a, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        az.append(float(a[2]))
        obs, r, done, trunc, info = env.step(a)
    ok += bool(info['stage_success'])
    print(f'ASSIST layout {env.layout} {env._arm()} handover {h0} success {info["stage_success"]} end {info["step"]} '
          f'dist {info["distance"]:.3f} horiz {info["horizontal"]:.3f} rot {info["rot_deg"]:.1f} disturbed {info["disturbed"]} '
          f'mean_a2_first10 {np.mean(az[:10]):.3f} handover_obs_target_minus_ee {np.round(first[20:23], 3).tolist()}', flush=True)
print(f'ASSIST_SUMMARY {ok}/{n}', flush=True)
env.close()
