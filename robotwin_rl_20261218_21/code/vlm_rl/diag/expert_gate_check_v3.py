# Check: does the official expert replay pass the v3 phase-1 gates (pre-grasp waypoint, then
# vertical descent) without disturbing the bottle beyond DISTURB_TOL before the grasp?
import sys, contextlib, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from replay_test import native, pre, chunk
import phase1_train_v3 as v3
e = native('adjust_bottle', 0)
fp_start = np.asarray(e.bottle.get_functional_point(0)[:3])
waypoint, switch_step, grasp_step, max_disturb, max_desc_horiz = 0, None, None, 0., 0.
for i, q in enumerate(np.concatenate([pre, chunk])):
    with contextlib.redirect_stdout(io.StringIO()):
        e.take_action(q.copy(), action_type='qpos')
    ee = np.asarray(e.robot.get_left_ee_pose()[:3]); fp = np.asarray(e.bottle.get_functional_point(0)[:3])
    if grasp_step is None:
        max_disturb = max(max_disturb, float(np.linalg.norm(fp[:2] - fp_start[:2])))
    if waypoint == 0 and np.linalg.norm(ee - (fp + v3.PRE_OFFSET)) < v3.PRE_TOL:
        waypoint, switch_step = 1, i
    horiz = float(np.linalg.norm((ee - (fp + v3.GRASP_OFFSET))[:2]))
    if waypoint == 1 and grasp_step is None:
        max_desc_horiz = max(max_desc_horiz, horiz)
        if v3.reach_distance(ee, fp) < v3.GRASP_TOL and horiz < v3.HORIZ_TOL:
            grasp_step = i
    if e.eval_success: break
print('GATECHECK3 switch_step %s grasp_step %s max_disturb_before_grasp %.4f max_horiz_during_descent %.4f official %s'
      % (switch_step, grasp_step, max_disturb, max_desc_horiz, e.eval_success))
