# Trace deterministic staged-v12 rollouts from a checkpoint on held-out layouts: stage changes (step), gripper command,
# contact, fp0 position at each change and at the end, official success. Confirms that "official success" is a real
# grasp-lift-carry (contact held, fp0 above 0.9 m and outward) and not a loophole.
# usage: v12_rollout.py <run_dir> <ckpt_step|final> <count> [base_seed]
import sys, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from stable_baselines3 import PPO
import staged_train_v12 as v12

run, tag, count = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
base = int(sys.argv[4]) if len(sys.argv) > 4 else 1_000_000
import os
TRACE = int(os.environ.get('V12_TRACE', '0'))   # print every TRACE steps
d = run / 'staged'
if tag == 'final':
    model, norm = PPO.load(d / 'policy.zip', device='cpu'), pickle.load(open(d / 'vecnormalize.pkl', 'rb'))
else:
    model = PPO.load(d / 'checkpoints' / f'rl_model_{tag}_steps.zip', device='cpu')
    norm = pickle.load(open(d / 'checkpoints' / f'rl_model_vecnormalize_{tag}_steps.pkl', 'rb'))
env = v12.make_env(250)
seed, done, wins = base, 0, 0
while done < count:
    try:
        obs, _ = env.reset(seed=seed)
    except Exception as error:
        if type(error).__name__ != 'UnStableError':
            raise
        seed += 1
        continue
    stage, events = 0, []
    term = trunc = False
    while not (term or trunc):
        a, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        if TRACE and (info['step'] % TRACE == 0):
            fp0 = np.asarray(env.engine.bottle.get_functional_point(0)[:3])
            print(f"  T {info['step']} stage {info['stage']} wp {info['waypoint']} dist {info['distance']:.3f} horiz {info['horizontal']:.3f} "
                  f"rot {info['rot_deg']:.1f} cmd {info['grip_cmd']:.2f} grip {info['gripper']:.2f} contact {info['contact']} "
                  f"fp0 {np.round(fp0, 3).tolist()} a {np.round(a, 2).tolist()}", flush=True)
        if info['stage'] != stage:
            fp0 = np.asarray(env.engine.bottle.get_functional_point(0)[:3])
            events.append(f"s{info['stage']}@{info['step']} cmd {info['grip_cmd']:.2f} contact {info['contact']} fp0 {np.round(fp0, 3).tolist()}")
            stage = info['stage']
    fp0 = np.asarray(env.engine.bottle.get_functional_point(0)[:3])
    wins += info['official_success']
    print(f"ROLL seed {seed} {env._arm()} success {info['official_success']} failure {info['failure']} end {info['step']} "
          f"final fp0 {np.round(fp0, 3).tolist()} contact {info['contact']} grip_cmd {info['grip_cmd']:.2f} "
          f"gripper {info['gripper']:.2f} | " + ' ; '.join(events), flush=True)
    done += 1
    seed += 1
print(f'ROLL_SUMMARY {wins}/{count}', flush=True)
env.close()
