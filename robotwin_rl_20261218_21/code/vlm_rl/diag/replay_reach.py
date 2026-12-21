# Replay the recorded official expert (seed 0, prefix + chunk B) and log ee-to-fp0 distance per step.
import sys, json, contextlib, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from replay_test import native, pre, chunk
e = native('adjust_bottle', 0)
side_left = e.qpose_tag == 0
get_ee = e.robot.get_left_ee_pose if side_left else e.robot.get_right_ee_pose
h0 = e.bottle.get_functional_point(0)[2]
rows = []
for i, q in enumerate(np.concatenate([pre, chunk])):
    with contextlib.redirect_stdout(io.StringIO()):
        e.take_action(q.copy(), action_type='qpos')
    ee = np.asarray(get_ee()[:3]); fp = np.asarray(e.bottle.get_functional_point(0)[:3])
    body = np.asarray(e.bottle.get_pose().p)
    rows.append((i, float(np.linalg.norm(ee - fp)), float(np.linalg.norm(ee - body)), float(fp[2] - h0), float(q[6]), bool(e.eval_success)))
    if e.eval_success: break
print('side_left', side_left, 'n_prefix', len(pre), 'n_chunk', len(chunk))
for r in rows[::5] + rows[-3:]:
    print('step %3d d_fp0 %.3f d_body %.3f lift %.3f grip %.2f succ %s' % r)
print('MIN d_fp0 %.3f  MIN d_body %.3f  final_success %s' % (min(r[1] for r in rows), min(r[2] for r in rows), rows[-1][5]))
