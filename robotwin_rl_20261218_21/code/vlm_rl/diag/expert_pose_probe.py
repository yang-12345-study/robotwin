# Probe: expert grasp/pre-grasp poses from choose_grasp_pose (geometry only), cost per call, offsets from fp0,
# and the rotation angle between the home ee orientation and the target (and its 180-deg-about-x twin).
import sys, time, contextlib, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from transforms3d.quaternions import quat2mat, qmult
from robotwin_env import native
FLIP = np.array([0., 1., 0., 0.])  # 180 deg about local x (wxyz)
def angle(qa, qb):
    return float(np.degrees(2 * np.arccos(min(1., abs(float(np.dot(qa, qb)) / np.linalg.norm(qa) / np.linalg.norm(qb))))))
seed, found = int(sys.argv[1]), 0
while found < int(sys.argv[2]):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            e = native('adjust_bottle', seed)
    except Exception as err:
        if type(err).__name__ != 'UnStableError': raise
        seed += 1; continue
    arm = 'right' if e.qpose_tag == 1 else 'left'
    fp0 = np.asarray(e.bottle.get_functional_point(0)[:3])
    t = time.time()
    pre, pose = e.choose_grasp_pose(e.bottle, arm_tag=arm, pre_dis=0.1, target_dis=0)
    dt = time.time() - t
    home = np.asarray((e.robot.get_left_ee_pose if arm == 'left' else e.robot.get_right_ee_pose)())
    q = np.asarray(pose[3:]); q2 = qmult(q, FLIP)
    axis = quat2mat(q)[:, 0]
    print(f'POSE seed {seed} {arm} t={dt:.3f}s grasp_off={np.round(np.asarray(pose[:3]) - fp0, 3).tolist()} '
          f'pre_off={np.round(np.asarray(pre[:3]) - fp0, 3).tolist()} same_quat={np.allclose(pre[3:], pose[3:])} '
          f'approach={np.round(axis, 2).tolist()} home_vs_target={angle(home[3:], q):.0f} home_vs_twin={angle(home[3:], q2):.0f} '
          f'quat={np.round(q, 3).tolist()}', flush=True)
    e.close_env(); found += 1; seed += 1
