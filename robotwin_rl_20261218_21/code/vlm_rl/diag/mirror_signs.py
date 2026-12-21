# Find the per-joint sign vector s such that right_arm = s * left_arm gives a right ee pose that is
# the x-mirror of the left ee pose. Pure kinematics: set articulation qpos directly, read ee poses.
import sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import robotwin_env as rw
e = rw.native('adjust_bottle', 0)
r = e.robot
ent = r.left_entity
names = [j.get_name() for j in ent.get_active_joints()]
li = [names.index(j.get_name()) for j in r.left_arm_joints]
ri = [names.index(j.get_name()) for j in r.right_arm_joints]
print('dual', ent is r.right_entity, 'left', [names[i] for i in li], 'right', [names[i] for i in ri])
lims = np.array([j.get_limits()[0] for j in r.left_arm_joints])
rlims = np.array([j.get_limits()[0] for j in r.right_arm_joints])
print('left limits', np.round(lims, 3).tolist()); print('right limits', np.round(rlims, 3).tolist())
q0 = ent.get_qpos().copy()
home_l = np.asarray(r.get_left_ee_pose()[:3]); home_r = np.asarray(r.get_right_ee_pose()[:3])
print('home ee left', np.round(home_l, 4), 'right', np.round(home_r, 4))
rng = np.random.default_rng(0)
trials = []
for _ in range(6):
    lo, hi = np.maximum(lims[:, 0], -.6), np.minimum(lims[:, 1], .6)
    trials.append(rng.uniform(lo, hi))

def ee_after(ql, qr):
    q = q0.copy(); q[li] = ql; q[ri] = qr
    ent.set_qpos(q)
    return np.asarray(r.get_left_ee_pose()[:3]), np.asarray(r.get_right_ee_pose()[:3])

# x mirror about the midpoint of the two home ee positions
cx = (home_l[0] + home_r[0]) / 2
results = []
for signs in itertools.product([1, -1], repeat=6):
    s = np.array(signs, float)
    err = 0.
    for d in trials:
        qr = np.clip(s * d, rlims[:, 0], rlims[:, 1])
        pl, pr = ee_after(d, qr)
        mirrored = np.array([2 * cx - pl[0], pl[1], pl[2]])
        err = max(err, float(np.linalg.norm(mirrored - pr)))
    results.append((err, signs))
results.sort()
for err, signs in results[:4]:
    print('MIRROR signs', signs, 'max_err_m %.5f' % err)
ent.set_qpos(q0)
e.close_env()
