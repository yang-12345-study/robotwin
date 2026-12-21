import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from transforms3d.quaternions import quat2mat
import robotwin_env as rw
e = rw.native("adjust_bottle", 0); r = e.robot; ent = r.left_entity
names = [j.get_name() for j in ent.get_active_joints()]
li = [names.index(j.get_name()) for j in r.left_arm_joints]; ri = [names.index(j.get_name()) for j in r.right_arm_joints]
q0 = ent.get_qpos().copy(); M = np.diag([-1., 1., 1.])
rng = np.random.default_rng(1); trials = [rng.uniform(-.6, .6, 6) for _ in range(6)]
for s6 in (1, -1):
    s = np.array([-1, 1, 1, 1, -1, s6], float); err = 0.
    for d in trials:
        q = q0.copy(); q[li] = d; q[ri] = s * d; ent.set_qpos(q)
        Rl = quat2mat(r.get_left_ee_pose()[3:]); Rr = quat2mat(r.get_right_ee_pose()[3:])
        # mirrored frame: reflect, then flip the lateral gripper axis back to a right-handed frame
        best = min(np.linalg.norm(M @ Rl @ D - Rr) for D in (np.diag([1,1,1.]), np.diag([-1,1,1.]), np.diag([1,-1,1.]), np.diag([1,1,-1.]), np.diag([-1,-1,1.]), np.diag([-1,1,-1.]), np.diag([1,-1,-1.])))
        err = max(err, float(best))
    print("ORIENT s6", s6, "max_frobenius_err %.4f" % err)
