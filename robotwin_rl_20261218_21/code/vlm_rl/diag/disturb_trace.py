import sys, contextlib, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from replay_test import native, pre, chunk
e = native("adjust_bottle", 0)
f0 = np.asarray(e.bottle.get_functional_point(0)[:3]); b0 = np.asarray(e.bottle.get_pose().p)
for i, q in enumerate(np.concatenate([pre, chunk])[:75]):
    with contextlib.redirect_stdout(io.StringIO()):
        e.take_action(q.copy(), action_type="qpos")
    f = np.asarray(e.bottle.get_functional_point(0)[:3]); b = np.asarray(e.bottle.get_pose().p)
    ee = np.asarray(e.robot.get_left_ee_pose()[:3])
    if i % 3 == 0 or i in (49,):
        print("TRACE %2d fp0_dxy %.4f body_dxy %.4f ee_z_above_fp0 %.3f grip %.2f" % (i, np.linalg.norm(f[:2]-f0[:2]), np.linalg.norm(b[:2]-b0[:2]), ee[2]-f[2], q[6]))
