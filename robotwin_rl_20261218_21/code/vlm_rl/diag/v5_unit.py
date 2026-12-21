import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_train_v5 as v5
env = v5.DescentEnv(1, 160, True)
obs, _ = env.reset(seed=1_000_000)
off = 0 if env.engine.qpose_tag == 0 else 7
a = np.full(7, .5, np.float32); a[6] = -1.
_, r0, *_ , i0 = env.step(a)
t0 = i0["target"][off:off+7] - env.q[off:off+7]  # unused, keep target vs pre-step q below
q_before = env.q.copy(); env.waypoint = 1
_, r1, term, trunc, i1 = env.step(a)
print("UNIT wp1 target-q joint deltas", np.round((i1["target"] - q_before)[off:off+6], 4), "grip target", round(float(i1["target"][off+6]), 3), "reward", round(float(r1), 4), "finite", np.isfinite(r1))
env.close()
