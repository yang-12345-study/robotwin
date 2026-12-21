# Checks for staged_train_v12 before training.
# A (scripted full task from the CANONICAL observation): stage 0 = v10 scripted approach; stage 1 hold + close;
#   stage 2 lift straight up; stage 3 move fp0 towards the goal (obs 37:40) keeping the gripper closed.
#   Must reach official success on held-out layouts of both sides; prints the step of every stage change.
# B (random actions): no crash, stage stays 0, observation finite, shape 41.
# usage: v12_check.py <count> <base_seed>
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import staged_train_v12 as v12
import phase1_train_v9 as v9
import phase1_train_v10 as v10

count, base = int(sys.argv[1]), int(sys.argv[2])
env = v12.make_env(250)


def scripted(obs, stage):
    if stage == 0:
        return v10.scripted_action(obs)
    a = np.zeros(7, np.float32)
    a[3:6] = np.clip(obs[28:31] / v9.ROT_STEP, -1, 1)
    a[6] = -1.
    if stage == 1:
        a[:3] = np.clip(obs[20:23] / v9.POS_STEP, -1, 1)
    elif stage == 2:
        a[2] = 1.
    else:
        a[:3] = np.clip(obs[37:40] / v9.POS_STEP, -1, 1)
    return a


seed, done, wins = base, 0, 0
while done < count:
    try:
        obs, _ = env.reset(seed=seed)
    except Exception as error:
        if type(error).__name__ != 'UnStableError':
            raise
        seed += 1
        continue
    assert obs.shape == (41,), obs.shape
    term = trunc = False
    changes, ret, stage = [], 0., 0
    while not (term or trunc):
        obs, r, term, trunc, info = env.step(scripted(obs, stage))
        ret += r
        if info['stage'] != stage:
            changes.append((info['stage'], info['step'], round(r, 2)))
            stage = info['stage']
    wins += info['official_success']
    print(f'A seed {seed} {env._arm()} success {info["official_success"]} failure {info["failure"]} step {info["step"]} '
          f'stage_changes {changes} rise {info["rise"]:.3f} goal_dist {info["goal_dist"]:.3f} grip_cmd {info["grip_cmd"]:.2f} '
          f'gripper {info["gripper"]:.2f} contact {info["contact"]} ik_fails {info["ik_fails"]} return {ret:.2f}', flush=True)
    done += 1
    seed += 1
print(f'A_SUMMARY scripted official success {wins}/{count}', flush=True)

rng = np.random.default_rng(0)
obs, _ = env.reset(seed=base)
finite, stages = True, set()
for t in range(60):
    obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, 7).astype(np.float32))
    finite &= bool(np.isfinite(obs).all() and np.isfinite(r))
    stages.add(info['stage'])
    if term or trunc:
        break
print(f'B random: steps {t + 1} finite {finite} stages {sorted(stages)} failure {info["failure"]}', flush=True)
env.close()
