"""Phase-1 PPO, v9 = v8 (expert-pose target with orientation, same gates, reward and 31-D observation)
with END-EFFECTOR DELTA actions instead of joint deltas.

Why: with joint-delta actions, v8 policies (rotation weight 1.0 and 0.3, 3 seeds each) learn the
orientation but crawl towards the target and reach no pre-grasp waypoint within 200-400k steps:
keeping the gripper pointing down while translating needs coordinated joint motion.

Action (7-D, in [-1, 1]): world-frame gripper translation a[0:3] * POS_STEP, world-frame rotation
vector a[3:6] * ROT_STEP (applied about the gripper point), gripper a[6] * 0.1 (as before). The target
gripper pose is mapped to the end link through the fixed link->gripper transform and solved with
SAPIEN pinocchio CLIK from the current joints; the 14-D joint target goes through take_action('qpos')
exactly like v3-v8 steps. Mirror (right side): translation x negated, rotation vector (x, -y, -z);
observation canonicalisation is v8's (diag/v9_check.py).
"""
import argparse
import functools
import json
import time
from pathlib import Path

import numpy as np
import sapien
import transforms3d as t3d
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
import gymnasium as gym

from robotwin_env import read
import phase1_train_v8 as v8
from phase1_train_v6 import NormalizedPolicy

POS_STEP = .01
ROT_STEP = .05
ROT_WEIGHT = .3


def pose_matrix(p, q):
    m = np.eye(4)
    m[:3, :3] = t3d.quaternions.quat2mat(q)
    m[:3, 3] = p
    return m


class ArmIK:
    def __init__(self, engine, arm):
        r = engine.robot
        self.entity = r.left_entity if arm == 'left' else r.right_entity
        self.model = self.entity.create_pinocchio_model()
        self.link = (r.left_ee if arm == 'left' else r.right_ee).get_child_link()
        self.link_index = [l.get_name() for l in self.entity.get_links()].index(self.link.get_name())
        names = [j.get_name() for j in self.entity.get_active_joints()]
        self.idx = [names.index(j.get_name()) for j in (r.left_arm_joints if arm == 'left' else r.right_arm_joints)]
        self.mask = np.zeros(len(names), np.int32)
        self.mask[self.idx] = 1

    def link_matrix(self):
        pose = self.link.entity_pose
        return pose_matrix(np.asarray(pose.p, float), np.asarray(pose.q, float))

    def solve(self, link_target):
        world = sapien.Pose(p=link_target[:3, 3], q=t3d.quaternions.mat2quat(link_target[:3, :3]))
        local = self.entity.get_root_pose().inv() * world
        q, ok, err = self.model.compute_inverse_kinematics(
            self.link_index, local, initial_qpos=np.asarray(self.entity.get_qpos(), float),
            active_qmask=self.mask, max_iterations=200)
        return np.asarray(q)[self.idx], bool(ok)


class EEDeltaEnv(v8.OrientEnv):
    def __init__(self, phase, horizon, arm_only=True, rot_weight=ROT_WEIGHT):
        super().__init__(phase, horizon, True, rot_weight)
        self.action_space = gym.spaces.Box(-1., 1., (7,), np.float32)
        self._ik_engine = None

    def _ik(self):
        if self._ik_engine is not self.engine:
            self.ik = ArmIK(self.engine, self._arm())
            ee = self._ee_pose()
            # Fixed transform: gripper pose expressed in the end-link frame.
            self.link_to_ee = np.linalg.inv(self.ik.link_matrix()) @ pose_matrix(ee[:3], ee[3:])
            self.ik_fails = 0
            self._ik_engine = self.engine
        return self.ik

    def _world_action(self, action):
        return np.clip(np.asarray(action, np.float32), -1., 1.)

    def step(self, action):
        if self.engine is None or self.done:
            raise gym.error.ResetNeeded('reset required')
        a = self._world_action(action)
        ik = self._ik()
        ee = self._ee_pose()
        dr = a[3:6].astype(float) * ROT_STEP
        angle = float(np.linalg.norm(dr))
        rot = t3d.axangles.axangle2mat(dr / angle, angle) if angle > 1e-9 else np.eye(3)
        target_ee = pose_matrix(ee[:3] + a[:3].astype(float) * POS_STEP, np.zeros(4) + [1, 0, 0, 0])
        target_ee[:3, :3] = rot @ t3d.quaternions.quat2mat(ee[3:])
        q_arm, ok = ik.solve(target_ee @ np.linalg.inv(self.link_to_ee))
        self.ik_fails += int(not ok)
        e = self.engine
        off = 0 if e.qpose_tag == 0 else 7
        target = self.q.copy()
        target[off:off + 6] = q_arm
        target[off + 6] = np.clip(self.q[off + 6] + .1 * a[6], 0, 1)
        e.take_action(target, action_type='qpos')
        self.q, self.rgb = read(e)
        official_success = bool(e.eval_success)
        timeout = not official_success and bool(e.take_action_cnt >= e.step_lim)
        info = dict(is_success=official_success, layout=self.layout, target=target, step=e.take_action_cnt)
        return self._finish(float(official_success), official_success, timeout, info)

    def _finish(self, sparse, official_success, timeout, info):
        # Identical to v8.OrientEnv.step after the simulator step.
        _, ee, bottle, side = self._state()
        angle = self._rotation()[1]
        switched = (self.waypoint == 0 and np.linalg.norm(ee - (bottle + self.pre_off)) < v8.PRE_TOL
                    and angle < v8.PRE_ROT_TOL)
        if switched:
            self.waypoint = 1
        obs = self._state()[0]
        grasp = bottle + self.grasp_off
        distance = float(np.linalg.norm(ee - grasp))
        horizontal = float(np.linalg.norm((ee - grasp)[:2]))
        gripper = self._gripper()
        disturbed = bool(np.linalg.norm(bottle[:2] - self.initial_xy) > v8.DISTURB_TOL)
        reached = bool(self.waypoint == 1 and distance < v8.GRASP_TOL and horizontal < v8.HORIZ_TOL
                       and angle < v8.ROT_TOL and gripper >= v8.GRIPPER_OPEN)
        terminal = bool(reached or official_success or disturbed)
        truncated = bool(not terminal and (timeout or info['step'] >= self.horizon))
        self.done = terminal or truncated
        potential = self._potential(ee, bottle, side)
        shaped = .5 if switched else potential - self.potential
        reward = shaped - .002 + float(reached) + 2. * sparse - float(disturbed)
        self.potential = potential
        return obs, reward, terminal, truncated, dict(
            info, stage_success=reached, official_success=bool(official_success), distance=distance,
            bottle_height=float(bottle[2]), waypoint=self.waypoint, horizontal=horizontal,
            disturbed=disturbed, rot_deg=float(np.degrees(angle)), gripper=gripper, ik_fails=self.ik_fails)


class MirrorEEDeltaEnv(EEDeltaEnv):
    def _state(self):
        state, ee, bottle, side = super()._state()
        if side > 0:
            state = v8.mirror_obs8(state)
        return state, ee, bottle, side

    def _world_action(self, action):
        a = super()._world_action(action).copy()
        if self.engine.qpose_tag == 1:
            a[0] = -a[0]           # translation: reflect x
            a[4], a[5] = -a[4], -a[5]  # rotation vector: (x, -y, -z)
        return a


def make_env(horizon, arm_only=True, rot_weight=ROT_WEIGHT):
    return MirrorEEDeltaEnv(1, horizon, True, rot_weight)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=400000)
    parser.add_argument('--n-envs', type=int, default=8)
    parser.add_argument('--rollout-total', type=int, default=2048)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--horizon', type=int, default=160)
    parser.add_argument('--eval', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log-std-init', type=float, default=-1.2)
    parser.add_argument('--eval-every', type=int, default=20000)
    parser.add_argument('--curve-eval', type=int, default=10)
    parser.add_argument('--rot-weight', type=float, default=ROT_WEIGHT)
    args = parser.parse_args()
    n_steps = args.rollout_total // args.n_envs
    if n_steps * args.n_envs != args.rollout_total or (args.rollout_total % args.batch):
        parser.error('rollout-total must be divisible by n-envs and by batch')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(dict(
        vars(args), ACTION='ee_delta', POS_STEP=POS_STEP, ROT_STEP=ROT_STEP, ROT_WEIGHT=args.rot_weight,
        PRE_ROT_TOL_deg=float(np.degrees(v8.PRE_ROT_TOL)), ROT_TOL_deg=float(np.degrees(v8.ROT_TOL)),
        HORIZ_TOL=v8.HORIZ_TOL, GRIPPER_OPEN=v8.GRIPPER_OPEN), default=str, indent=2))
    phase_dir = out / 'phase1'
    phase_dir.mkdir()
    venv = make_vec_env(functools.partial(make_env, args.horizon, True, args.rot_weight), n_envs=args.n_envs,
                        seed=args.seed, vec_env_cls=SubprocVecEnv, vec_env_kwargs=dict(start_method='spawn'))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10., gamma=.99)
    eval_env = make_env(args.horizon, True, args.rot_weight)
    try:
        model = PPO('MlpPolicy', venv, n_steps=n_steps, batch_size=args.batch, learning_rate=args.lr,
                    seed=args.seed, device='cpu', verbose=1, policy_kwargs=dict(log_std_init=args.log_std_init))
        before = model.policy.parameters_to_vector().copy()
        callbacks = [
            CheckpointCallback(max(1, 20480 // args.n_envs), str(phase_dir / 'checkpoints'), save_vecnormalize=True),
            v8.CurveCallback(eval_env, venv, args.eval_every, args.curve_eval, phase_dir / 'curve.jsonl'),
        ]
        print(f'v9 (ee-delta actions, orientation-aware, mirrored) phase 1: {args.steps} steps', flush=True)
        start = time.monotonic()
        model.learn(args.steps, callback=callbacks)
        elapsed = time.monotonic() - start
        after = model.policy.parameters_to_vector()
        if not np.isfinite(after).all() or np.array_equal(before, after):
            raise RuntimeError('PPO weights are non-finite or unchanged')
        model.save(phase_dir / 'policy.zip')
        venv.save(str(phase_dir / 'vecnormalize.pkl'))
        restored = PPO.load(phase_dir / 'policy.zip', device='cpu')
        np.testing.assert_array_equal(after, restored.policy.parameters_to_vector())
        result = dict(phase=1, steps=model.num_timesteps, training_seconds=elapsed,
                      **v8.evaluate(NormalizedPolicy(restored, venv), eval_env, args.eval))
        (phase_dir / 'evaluation.json').write_text(json.dumps(result, indent=2))
        (out / 'summary.json').write_text(json.dumps([result], indent=2))
        print(json.dumps(result), flush=True)
    finally:
        venv.close()
        eval_env.close()


if __name__ == '__main__':
    main()
