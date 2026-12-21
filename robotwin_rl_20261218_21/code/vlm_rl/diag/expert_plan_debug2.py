# Debug 2: call the arm planner directly for the expert's constrained descent; compare RRT plan_pose and plan_screw.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from robotwin_env import native
seed = int(sys.argv[1])
e = native('adjust_bottle', seed)
arm = 'right' if e.qpose_tag == 1 else 'left'
tag, actions = e.grasp_actor(e.bottle, arm_tag=arm, pre_grasp_dis=0.1)
print('MOVE1', e.move((tag, [actions[0]])), flush=True)
planner = e.robot.right_planner if arm == 'right' else e.robot.left_planner
print('PLANNER', type(planner).__name__, getattr(planner, 'planner_type', None), flush=True)
import inspect
src = inspect.getsource(type(e.robot).right_plan_path if arm == 'right' else type(e.robot).left_plan_path)
print(src[:1500], flush=True)
target = actions[1].target_pose
# Reproduce the robot wrapper's call to inspect the planner status.
fn = e.robot.right_plan_path if arm == 'right' else e.robot.left_plan_path
try:
    r = fn(target, constraint_pose=[1, 1, 1, 0, 0, 0])
    print('PLAN_PATH status', r.get('status'), flush=True)
except Exception as err:
    print('PLAN_PATH error', repr(err), flush=True)
try:
    r = fn(target)
    print('PLAN_PATH no-constraint status', r.get('status'), flush=True)
except Exception as err:
    print('PLAN_PATH no-constraint error', repr(err), flush=True)
e.close_env()
