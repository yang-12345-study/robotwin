# Check: does the official expert replay pass the v2 phase-1 (reach) and phase-2 (lift) gates?
import sys, contextlib, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from replay_test import native, pre, chunk
from phase1_train_v2 import reach_distance, REACH_TOL, HOLD_TOL
e = native('adjust_bottle', 0)
h0 = e.bottle.get_functional_point(0)[2]
reach_step = lift_step = None; streak = 0; dmin = 9
for i, q in enumerate(np.concatenate([pre, chunk])):
    with contextlib.redirect_stdout(io.StringIO()):
        e.take_action(q.copy(), action_type='qpos')
    ee = np.asarray(e.robot.get_left_ee_pose()[:3]); fp = np.asarray(e.bottle.get_functional_point(0)[:3])
    d = reach_distance(ee, fp); dmin = min(dmin, d)
    if reach_step is None and d < REACH_TOL: reach_step = i
    streak = streak + 1 if (fp[2] > h0 + .05 and d < HOLD_TOL) else 0
    if lift_step is None and streak >= 3: lift_step = i
    if e.eval_success: break
print('GATECHECK min_reach_dist %.4f reach_step %s lift_step %s official_success %s' % (dmin, reach_step, lift_step, e.eval_success))
