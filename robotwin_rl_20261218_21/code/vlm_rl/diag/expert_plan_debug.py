# Debug: why does the expert's planned descent fail on this node? Print planner output per move.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from robotwin_env import native
seed = int(sys.argv[1])
e = native('adjust_bottle', seed)
arm = 'right' if e.qpose_tag == 1 else 'left'
print('SIDE', arm, 'plan_success', e.plan_success, 'planner', type(e.robot.left_planner).__name__ if hasattr(e.robot, 'left_planner') else None, flush=True)
tag, actions = e.grasp_actor(e.bottle, arm_tag=arm, pre_grasp_dis=0.1)
for a in actions:
    print('ACTION', a.action, np.round(np.asarray(a.target_pose if a.action == 'move' else [a.target_gripper_pos]), 4).tolist(), a.args, flush=True)
for a in actions:
    ok = e.move((tag, [a]))
    ee = (e.robot.get_left_ee_pose if arm == 'left' else e.robot.get_right_ee_pose)()
    print('\nDONE', a.action, 'ok', ok, 'plan_success', e.plan_success, 'ee', np.round(ee, 4).tolist(), flush=True)
    if not ok:
        break
e.close_env()
