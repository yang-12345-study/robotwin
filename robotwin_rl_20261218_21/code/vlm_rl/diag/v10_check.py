# Checks for phase1_train_v10 before training.
# A: start_prob 1 on training resets -> every episode is handed over at waypoint 1 (assisted True), handover step
#    recorded; the same scripted controller continued after the handover passes the gate (the handed-over state
#    is a normal mid-episode state).
# B: evaluation seeds never assisted (start_prob 1).
# C: descent weight 10 -> potential at waypoint 1 differs from v9 by exactly -(10 - 2) * min(dist, 1); waypoint 0 equal.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import phase1_train_v10 as v10

env = v10.make_env(160, start_prob=1.)
env.reset(seed=123)          # seeds the env RNG like make_vec_env does
handover, passed, n = [], 0, 0
while n < 6:
    try:
        obs, _ = env.reset()
    except Exception as error:
        if type(error).__name__ != 'UnStableError':
            raise
        continue
    n += 1
    step0, wp0 = env.engine.take_action_cnt, env.waypoint
    term = trunc = False
    while not (term or trunc):
        obs, r, term, trunc, info = env.step(v10.scripted_action(obs))
    handover.append(step0)
    passed += bool(info['stage_success'])
    print(f'A layout {env.layout} assisted {env.assisted} waypoint_at_handover {wp0} handover_step {step0} '
          f'continued_gate {info["stage_success"]} end_step {info["step"]}', flush=True)
print(f'A_SUMMARY assisted_gate {passed}/{n} handover_steps {handover}', flush=True)

flags = []
for seed in range(1_000_000, 1_000_004):
    try:
        env.reset(seed=seed)
    except Exception as error:
        if type(error).__name__ != 'UnStableError':
            raise
        continue
    flags.append((env.assisted, env.waypoint, env.engine.take_action_cnt))
print('B eval resets (assisted, waypoint, step):', flags, flush=True)
env.close()

e9 = v10.v9.make_env(160)
e10 = v10.make_env(160, descent_weight=10.)
for e in (e9, e10):
    e.reset(seed=1_000_000)
diffs = []
for t in range(60):
    obs9 = e9._state()[0]
    a = v10.scripted_action(obs9)
    _, _, d9, tr9, i9 = e9.step(a)
    _, _, d10, tr10, i10 = e10.step(a)
    _, ee, b, s = e10._state()
    dist = min(float(np.linalg.norm(ee - e10._target(b))), 1.)
    diffs.append((e10.waypoint, round(e10.potential - e9.potential, 5), round(-(10 - 2) * dist if e10.waypoint == 1 else 0., 5)))
    if d9 or tr9 or d10 or tr10:
        break
bad = [x for x in diffs if abs(x[1] - x[2]) > 1e-4]
print(f'C potential diff checks {len(diffs)} mismatches {len(bad)} sample {diffs[::10]}', flush=True)
e9.close()
e10.close()
