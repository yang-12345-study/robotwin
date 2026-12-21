import sys, contextlib, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import robotwin_env as rw
from replay_test import pre
e = rw.native("adjust_bottle", 0)
def shot():
    type(e)._update_render(e)
    return e.get_obs()["observation"]["head_camera"]["rgb"].astype(int)
a = shot(); ee_a = np.asarray(e.robot.get_left_ee_pose()[:3])
with contextlib.redirect_stdout(io.StringIO()):
    for q in pre[:60]: e.take_action(q.copy(), action_type="qpos")
b = shot(); ee_b = np.asarray(e.robot.get_left_ee_pose()[:3])
print("RENDER fast=%s ee_moved %.3f m  pixel_changed %d  mean_abs %.2f" % (rw.FAST_STATE, np.linalg.norm(ee_b-ee_a), (np.abs(a-b).sum(2) > 30).sum(), np.abs(a-b).mean()))
