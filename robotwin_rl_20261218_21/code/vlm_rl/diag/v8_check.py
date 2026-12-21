# Checks for phase1_train_v8 before training.
# A (expert gate): on held-out layouts the official expert (planner pre-grasp move, then its descent as a
#   straight line, see grasp_check.py) must pass the v8 waypoint switch and the v8 phase-1 success gate,
#   and then lift the bottle with the shared close-and-lift tail.
# B (mirror): identical canonical actions from home on a left and a right layout must give the same
#   canonical world-frame ee rotation change, using the same (x, -y, -z) map as mirror_obs8.
# usage: v8_check.py <count> <base_seed>
import sys, contextlib, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import transforms3d as t3d
import phase1_train_v8 as v8
from grasp_check import quiet, ee_pose, fp, straight, tail

count, base = int(sys.argv[1]), int(sys.argv[2])


def gate_values(env):
    e = env.engine
    b, pose = fp(e), ee_pose(e, env._arm())
    pre_err = float(np.linalg.norm(pose[:3] - (b + env.pre_off)))
    grasp = b + env.grasp_off
    return pre_err, float(np.linalg.norm(pose[:3] - grasp)), float(np.linalg.norm((pose[:3] - grasp)[:2])), \
        float(np.degrees(env._rotation()[1]))


env = v8.make_env(160)
seed, done, passed, lifted = base, 0, 0, 0
while done < count:
    try:
        obs, _ = env.reset(seed=seed)
    except Exception as error:
        if type(error).__name__ != 'UnStableError':
            raise
        seed += 1
        continue
    e, arm = env.engine, env._arm()
    assert obs.shape == (31,)
    start_rot = float(np.degrees(env._rotation()[1]))
    tag, actions = e.grasp_actor(e.bottle, arm_tag=arm, pre_grasp_dis=0.1)
    moves = [a for a in actions if a.action == 'move']
    ok = bool(tag is not None and len(moves) == 2 and quiet(e.move, (tag, moves[:1])))
    pre_err, _, _, pre_rot = gate_values(env)
    switch = ok and pre_err < v8.PRE_TOL and np.radians(pre_rot) < v8.PRE_ROT_TOL
    straight(e, arm, np.asarray(moves[1].target_pose[:3], float) - ee_pose(e, arm)[:3], 1.)
    _, dist, horiz, rot = gate_values(env)
    gripper = float(e.robot.get_left_arm_jointState()[6] if arm == 'left' else e.robot.get_right_arm_jointState()[6])
    success = bool(switch and dist < v8.GRASP_TOL and horiz < v8.HORIZ_TOL and np.radians(rot) < v8.ROT_TOL
                   and gripper >= v8.GRIPPER_OPEN)
    t = tail(e, arm, env.initial_height)
    passed += success
    lifted += t['lifted']
    print(f'EXPERT seed {seed} {arm} start_rot {start_rot:.0f} | pre_err {pre_err:.3f} pre_rot {pre_rot:.1f} switch {switch} '
          f'| dist {dist:.3f} horiz {horiz:.3f} rot {rot:.1f} gripper {gripper:.2f} success {success} | lifted {t["lifted"]} '
          f'dz {t["lift_dz"]:.3f}', flush=True)
    done += 1
    seed += 1
print(f'EXPERT_SUMMARY gate {passed}/{count} lifted {lifted}/{count}', flush=True)

# B: mirror consistency of the rotation channel.
rng = np.random.default_rng(0)
acts = rng.uniform(-1, 1, (12, 7)).astype(np.float32)
acts[:, 6] = 0.
res = {}
for side in (0, 1):
    s = base
    while True:
        try:
            obs0, _ = env.reset(seed=s)
        except Exception as error:
            if type(error).__name__ != 'UnStableError':
                raise
            s += 1
            continue
        if env.engine.qpose_tag == side:
            break
        s += 1
    arm = env._arm()
    q0 = ee_pose(env.engine, arm)[3:]
    for a in acts:
        obs, *_ = env.step(a)
    q1 = ee_pose(env.engine, arm)[3:]
    r = t3d.quaternions.quat2mat(q1) @ t3d.quaternions.quat2mat(q0).T
    axis, ang = t3d.axangles.mat2axangle(r)
    w = np.asarray(axis) * ang
    if side == 1:
        w = np.array([w[0], -w[1], -w[2]])
    res[side] = dict(seed=s, w=w, obs0=obs0)
print(f'MIRROR seeds L{res[0]["seed"]} R{res[1]["seed"]} canonical_rot_delta L {np.round(res[0]["w"], 4).tolist()} '
      f'R {np.round(res[1]["w"], 4).tolist()} max_diff {np.max(np.abs(res[0]["w"] - res[1]["w"])):.4f} '
      f'norm {np.linalg.norm(res[0]["w"]):.3f}', flush=True)
print(f'MIRROR canonical start rot-error vec L {np.round(res[0]["obs0"][28:31], 3).tolist()} '
      f'R {np.round(res[1]["obs0"][28:31], 3).tolist()}', flush=True)
env.close()
