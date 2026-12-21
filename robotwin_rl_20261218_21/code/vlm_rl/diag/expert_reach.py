# Diagnostic: is the phase-1 reach threshold (ee-to-bottle fp0 < 0.055 m) attainable by the expert?
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from robotwin_env import native


def state(e):
    left = e.qpose_tag == 0
    ee = np.asarray((e.robot.get_left_ee_pose if left else e.robot.get_right_ee_pose)()[:3])
    fp = np.asarray(e.bottle.get_functional_point(0)[:3])
    body = np.asarray(e.bottle.get_pose().p)
    return dict(d_fp0=float(np.linalg.norm(ee - fp)), d_body=float(np.linalg.norm(ee - body)),
                ee=ee.round(3).tolist(), fp0=fp.round(3).tolist(), body=body.round(3).tolist())

rows = []
ArmTag = None
for seed in [int(s) for s in sys.argv[1:]]:
    try:
        e = native('adjust_bottle', seed)
    except Exception as err:
        print('skip', seed, type(err).__name__, flush=True); continue
    from envs.utils import ArmTag
    arm = ArmTag('right' if e.qpose_tag == 1 else 'left')
    r = dict(seed=seed, side=int(e.qpose_tag), start=state(e))
    e.move(e.grasp_actor(e.bottle, arm_tag=arm, pre_grasp_dis=0.1)); r['grasp'] = state(e)
    e.move(e.move_by_displacement(arm_tag=arm, z=0.1, move_axis='arm')); r['lift'] = state(e)
    r['plan_success'] = bool(e.plan_success); r['steps'] = int(e.take_action_cnt)
    print(json.dumps(r), flush=True); rows.append(r)
    e.close_env()
