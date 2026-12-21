# Checks for phase1_train_v11 before training.
# A: defaults reproduce v10/v9 potentials exactly (scripted rollout, every step).
# B: --horiz-weight 10 --horiz-slack 0 --descent-weight 10: at waypoint 1 the potential differs from v9 by
#    -(10-2)*min(d,1) + 4*max(h-0.03,0) - 10*h; equal at waypoint 0.
# C: the scripted controller (centres while descending) still passes the gate on 6 held-out layouts.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import phase1_train_v9 as v9
import phase1_train_v10 as v10
import phase1_train_v11 as v11


def lockstep(e_ref, e_new, seed, expect):
    for e in (e_ref, e_new):
        e.reset(seed=seed)
    bad, n = 0, 0
    while True:
        a = v10.scripted_action(e_ref._state()[0])
        _, _, d1, t1, _ = e_ref.step(a)
        _, _, d2, t2, info = e_new.step(a)
        _, ee, b, _ = e_new._state()
        err = ee - e_new._target(b)
        d, h = min(float(np.linalg.norm(err)), 1.), float(np.linalg.norm(err[:2]))
        want = expect(e_new.waypoint, d, h)
        bad += abs((e_new.potential - e_ref.potential) - want) > 1e-4
        n += 1
        if d1 or t1 or d2 or t2:
            return n, bad, info


ref = v9.make_env(160)
dflt = v11.make_env(160)
n, bad, _ = lockstep(ref, dflt, 1_000_000, lambda wp, d, h: 0.)
print(f'A defaults vs v9: steps {n} mismatches {bad}', flush=True)
dflt.close()
new = v11.make_env(160, descent_weight=10., horiz_weight=10., horiz_slack=0.)
n, bad, _ = lockstep(ref, new, 1_000_001,
                     lambda wp, d, h: 0. if wp == 0 else -(10 - 2) * d + 4 * max(h - .03, 0) - 10 * h)
print(f'B v11 potential vs v9: steps {n} mismatches {bad}', flush=True)
ref.close()
ok, rows, seed = 0, 0, 1_000_000
while rows < 6:
    try:
        obs, _ = new.reset(seed=seed)
    except Exception as error:
        if type(error).__name__ != 'UnStableError':
            raise
        seed += 1
        continue
    term = trunc = False
    ret = 0.
    while not (term or trunc):
        obs, r, term, trunc, info = new.step(v10.scripted_action(obs))
        ret += r
    ok += bool(info['stage_success'])
    rows += 1
    print(f'C seed {seed} {new._arm()} success {info["stage_success"]} step {info["step"]} horiz {info["horizontal"]:.3f} return {ret:.2f}', flush=True)
    seed += 1
print(f'C_SUMMARY scripted gate {ok}/{rows}', flush=True)
new.close()
