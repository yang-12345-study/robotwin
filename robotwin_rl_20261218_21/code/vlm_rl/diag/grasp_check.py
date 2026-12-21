# Phase-1 grasp check: does the learned approach end in a pose from which the bottle can be grasped?
# Sources per layout:
#   policy run dir -> v6 mirror policy (v4 env) runs until the phase-1 gate (or horizon / disturbance);
#   'expert'       -> official grasp_actor(pre_grasp_dis=0.1): planner move to its pre-grasp pose, then the
#                     0.1 m constrained descent re-done as a straight line (this node's mplib IK fails on the
#                     descent target: diag/expert_plan_debug2.py, "IK Failed! Cannot find valid solution").
# Both then run the SAME scripted tail: close gripper (official close_gripper) -> lift 0.1 m along world z
# as a straight line (SAPIEN pinocchio CLIK per 1 cm, executed through take_action qpos) -> hold 3 steps.
# Lifted = fp0 risen > 5 cm with gripper-bottle contact. Layouts from the 1.0M held-out block.
# Policy runs: config ACTION == ee_delta -> phase1_train_v9 env; config has ROT_WEIGHT -> v8 env; else v6 (v4 env).
# usage: grasp_check.py <out.jsonl> <count> <base_seed> <source> [<source> ...]
import sys, json, pickle, contextlib, io, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import sapien
from stable_baselines3 import PPO
import phase1_train_v3 as v3
from phase1_train_v6 import make_env
from robotwin_env import native, read_state


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def ee_pose(e, arm):
    return np.asarray((e.robot.get_left_ee_pose if arm == 'left' else e.robot.get_right_ee_pose)(), float)


def fp(e):
    return np.asarray(e.bottle.get_functional_point(0)[:3], float)


def contacts(e):
    return len(e.get_gripper_actor_contact_position(e.bottle.get_name()))


def approach_axis(quat_wxyz):
    # Gripper approach direction = ee frame x-axis (RoboTwin move_by_displacement 'arm' axis).
    w, x, y, z = quat_wxyz
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])


class ArmIK:
    def __init__(self, e, arm):
        r = e.robot
        self.entity = r.left_entity if arm == 'left' else r.right_entity
        self.model = self.entity.create_pinocchio_model()
        self.link = (r.left_ee if arm == 'left' else r.right_ee).get_child_link()
        self.link_index = [l.get_name() for l in self.entity.get_links()].index(self.link.get_name())
        names = [j.get_name() for j in self.entity.get_active_joints()]
        self.idx = [names.index(j.get_name()) for j in (r.left_arm_joints if arm == 'left' else r.right_arm_joints)]
        self.mask = np.zeros(len(names), np.int32)
        self.mask[self.idx] = 1

    def solve(self, world_pose):
        local = self.entity.get_root_pose().inv() * world_pose
        q, ok, err = self.model.compute_inverse_kinematics(
            self.link_index, local, initial_qpos=np.asarray(self.entity.get_qpos(), float),
            active_qmask=self.mask, max_iterations=500)
        return np.asarray(q)[self.idx], bool(ok), float(np.linalg.norm(err))


def straight(e, arm, delta, gripper, n=10):
    """Translate the end link by delta (world frame, orientation fixed) in n IK waypoints via take_action."""
    ik = ArmIK(e, arm)
    start = ik.link.entity_pose
    fails, worst = 0, 0.
    for k in range(1, n + 1):
        qa, ok, err = ik.solve(sapien.Pose(np.asarray(start.p) + np.asarray(delta) * k / n, start.q))
        fails += int(not ok)
        worst = max(worst, err)
        q, _ = read_state(e)
        off = 0 if arm == 'left' else 7
        q[off:off + 6] = qa
        q[off + 6] = gripper
        quiet(e.take_action, q, 'qpos')
    return fails, worst


def arrival(e, arm, h0, xy0):
    pose, b = ee_pose(e, arm), fp(e)
    q = np.asarray(e.robot.get_left_arm_jointState() if arm == 'left' else e.robot.get_right_arm_jointState(), float)
    axis = approach_axis(pose[3:])
    return dict(ee=pose.tolist(), fp=b.tolist(), arm_q=q.tolist(), gripper=float(q[6]),
                approach_axis=axis.tolist(), approach_down_deg=float(np.degrees(np.arccos(np.clip(-axis[2], -1, 1)))),
                gate_dist=v3.reach_distance(pose[:3], b),
                gate_horiz=float(np.linalg.norm((pose[:3] - (b + v3.GRASP_OFFSET))[:2])),
                disp_xy=float(np.linalg.norm(b[:2] - xy0)), dz=float(b[2] - h0),
                contacts_before_close=contacts(e))


def tail(e, arm, h0):
    r = {}
    before = fp(e)
    r['close_ok'] = bool(quiet(e.move, e.close_gripper(arm, pos=0.0)))
    after = fp(e)
    r['contacts_after_close'] = contacts(e)
    r['gripper_after_close'] = float((e.robot.get_left_gripper_val if arm == 'left' else e.robot.get_right_gripper_val)())
    r['close_push_xy'] = float(np.linalg.norm(after[:2] - before[:2]))
    r['lift_ik_fails'], r['lift_ik_err'] = straight(e, arm, [0., 0., .1], 0.)
    for _ in range(3):  # hold
        q, _ = read_state(e)
        quiet(e.take_action, q, 'qpos')
    b = fp(e)
    r['lift_dz'] = float(b[2] - h0)
    r['contacts_after_lift'] = contacts(e)
    r['hold_dist'] = v3.reach_distance(ee_pose(e, arm)[:3], b)
    r['lifted'] = bool(r['lift_dz'] > .05 and r['contacts_after_lift'] > 0)
    r['final_fp'] = b.tolist()
    return r


def run_policy(model, norm, env, seed):
    obs, _ = env.reset(seed=seed)
    e = env.engine
    arm = 'right' if e.qpose_tag == 1 else 'left'
    done = trunc = False
    while not (done or trunc):
        action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        obs, _, done, trunc, info = env.step(action)
    row = dict(side=arm, reached=bool(info['stage_success']), disturbed=bool(info['disturbed']),
               steps=int(info['step']), **arrival(e, arm, env.initial_height, env.initial_xy))
    if row['reached']:
        row.update(tail(e, arm, env.initial_height))
    return row


def run_expert(seed):
    e = quiet(native, 'adjust_bottle', seed)
    try:
        arm = 'right' if e.qpose_tag == 1 else 'left'
        b0 = fp(e)
        tag, actions = e.grasp_actor(e.bottle, arm_tag=arm, pre_grasp_dis=0.1)
        moves = [a for a in actions if a.action == 'move']
        ok = bool(tag is not None and len(moves) == 2 and quiet(e.move, (tag, moves[:1])))
        row = dict(side=arm, plan_ok=ok)
        if ok:
            drop = np.asarray(moves[1].target_pose[:3], float) - ee_pose(e, arm)[:3]
            row['descent_ik_fails'], row['descent_ik_err'] = straight(e, arm, drop, 1.)
        row.update(reached=ok, **arrival(e, arm, b0[2], b0[:2]))
        if ok:
            row.update(tail(e, arm, b0[2]))
        return row
    finally:
        e.close_env()


def policy_env(run):
    config = json.loads((Path(run) / 'config.json').read_text())
    horizon = int(config.get('horizon', 160))
    if config.get('ACTION') == 'ee_delta':
        import phase1_train_v9 as v9
        return v9.make_env(horizon)
    if 'ROT_WEIGHT' in config:
        import phase1_train_v8 as v8
        return v8.make_env(horizon)
    return make_env(160, True, base='v4')


def main():
    out = Path(sys.argv[1]).resolve()   # native() chdirs into RoboTwin: resolve every path first
    count, base = int(sys.argv[2]), int(sys.argv[3])
    sources = [s if s == 'expert' else str(Path(s).resolve()) for s in sys.argv[4:]]
    models = {}
    for s in sources:
        if s != 'expert':
            d = Path(s) / 'phase1'
            models[s] = (PPO.load(d / 'policy.zip', device='cpu'), pickle.load(open(d / 'vecnormalize.pkl', 'rb')),
                         policy_env(s))
    done, seed = 0, base
    with out.open('a') as f:
        while done < count:
            rows, unstable = [], False
            for s in sources:
                t = time.time()
                try:
                    row = run_expert(seed) if s == 'expert' else run_policy(*models[s], seed)
                except Exception as error:
                    if type(error).__name__ != 'UnStableError':
                        raise
                    unstable = True
                    break
                rows.append(dict(source=Path(s).name if s != 'expert' else 'expert', seed=seed,
                                 seconds=round(time.time() - t, 1), **row))
            if unstable:
                f.write(json.dumps(dict(seed=seed, unstable=True)) + '\n')
            else:
                for row in rows:
                    f.write(json.dumps(row) + '\n')
                    print('ROW', row['source'], seed, row['side'], 'reached', row['reached'],
                          'down_deg %.0f' % row['approach_down_deg'], 'lifted', row.get('lifted'),
                          'dz %.3f' % row.get('lift_dz', 0.), row['seconds'], flush=True)
                done += 1
            f.flush()
            seed += 1
    for m in models.values():
        m[2].close()


if __name__ == '__main__':
    main()
