# Probe 2: a fast geometric grasp target = choose_grasp_pose's contact-point selection without
# choose_best_pose (which plans up to 10 tilted candidates per contact point: 10-22 s per call).
# Compare against the planner-chosen expert pose on the same layouts.
import sys, time, contextlib, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import transforms3d as t3d
from robotwin_env import native
FLIP = np.array([0., 1., 0., 0.])
def angle(qa, qb):
    return float(np.degrees(2 * np.arccos(min(1., abs(float(np.dot(qa, qb)) / np.linalg.norm(qa) / np.linalg.norm(qb))))))

def fast_grasp_pose(e, arm):
    from envs._GLOBAL_CONFIGS import GRASP_DIRECTION_DIC
    from envs.utils.transforms import cal_quat_dis
    pref = e.robot.get_grasp_perfect_direction(arm)
    top_key = 'top_down_little_left' if arm == 'right' else 'top_down_little_right'
    best = dict(top=(1e9, None), side=(1e9, None), mix=(1e9, None))
    for i, _ in e.bottle.iter_contact_points():
        m = e.bottle.get_contact_point(i, 'matrix')
        if m is None:
            continue
        g = m @ np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
        p = g[:3, 3] + g[:3, :3] @ np.array([-0.12, 0, 0])
        q = t3d.quaternions.mat2quat(g[:3, :3])
        top, side = cal_quat_dis(q, GRASP_DIRECTION_DIC[top_key]), cal_quat_dis(q, GRASP_DIRECTION_DIC[pref])
        for k, v in (('top', top), ('side', side), ('mix', .7 * top + .3 * side)):
            if v < best[k][0]:
                best[k] = (v, (p, q, i))
    for k in ('top', 'side'):
        if best[k][0] < .15:
            return best[k][1]
    return best['mix'][1]

seed, found = int(sys.argv[1]), 0
while found < int(sys.argv[2]):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            e = native('adjust_bottle', seed)
    except Exception as err:
        if type(err).__name__ != 'UnStableError': raise
        seed += 1; continue
    arm = 'right' if e.qpose_tag == 1 else 'left'
    t = time.time(); p, q, i = fast_grasp_pose(e, arm); tf = time.time() - t
    with contextlib.redirect_stdout(io.StringIO()):
        pre, pose = e.choose_grasp_pose(e.bottle, arm_tag=arm, pre_dis=0.1, target_dis=0)
    pe, qe = np.asarray(pose[:3]), np.asarray(pose[3:])
    fp0 = np.asarray(e.bottle.get_functional_point(0)[:3])
    print(f'CMP seed {seed} {arm} fast_t={tf*1000:.1f}ms contact={i} fast_off={np.round(p - fp0, 3).tolist()} '
          f'pos_diff_cm={100*np.linalg.norm(p - pe):.2f} rot_diff_deg={angle(q, qe):.1f} twin_diff_deg={angle(t3d.quaternions.qmult(q, FLIP), qe):.1f} '
          f'fast_approach={np.round(t3d.quaternions.quat2mat(q)[:, 0], 2).tolist()}', flush=True)
    e.close_env(); found += 1; seed += 1
