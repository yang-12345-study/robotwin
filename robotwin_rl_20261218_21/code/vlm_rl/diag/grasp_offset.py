# Expert ee position in the bottle's local frame at grasp time (gripper closed, before lift).
import sys, contextlib, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from replay_test import native, pre, chunk
from transforms3d.quaternions import quat2mat
e = native('adjust_bottle', 0)
print('model_id', e.model_id, 'side', e.qpose_tag)
for i, q in enumerate(np.concatenate([pre, chunk])):
    with contextlib.redirect_stdout(io.StringIO()):
        e.take_action(q.copy(), action_type='qpos')
    if i in (40, 55, 72, 78):
        pose = e.bottle.get_pose(); R = quat2mat(pose.q)
        ee = np.asarray(e.robot.get_left_ee_pose()[:3])
        fp = np.asarray(e.bottle.get_functional_point(0)[:3])
        print(i, 'ee_local', np.round(R.T @ (ee - pose.p), 4), 'fp0_local', np.round(R.T @ (fp - pose.p), 4), 'ee_z-table', round(ee[2] - .752, 3))
