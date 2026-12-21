"""Phase-1 PPO, v8 = v6 (v4 env + left/right mirror) with an ORIENTATION-aware grasp target.

Why: the 12-20 grasp check (diag/grasp_check.py) showed that all three v6 policies pass the
position-only gate (60/60) but cannot grasp (0/60 lifted, 0/60 gripper-bottle contact): they arrive
with the gripper approach axis 68-112 deg from vertical, so the fingers (0.12 m along the ee x-axis)
are beside the bottle. The expert, with the same close-and-lift tail, lifts 20/20.

Changes from v6 (PPO setup, horizon, termination, action space unchanged):
  - Target pose = the expert's grasp pose: choose_grasp_pose's contact-point selection computed
    geometrically, without choose_best_pose (which plans up to 10 tilted candidates per contact point,
    10-22 s per call). diag/expert_pose_probe2.py: identical to the planner-chosen pose on 11/12
    layouts (1.2 cm / 5.7 deg on the other), 0.5 ms per call. Pre-grasp = 0.1 m back along the
    approach axis (pre_grasp_dis=0.1). Offsets are fixed relative to fp0 at reset and follow fp0.
    The 180-deg twin about the approach axis (parallel gripper symmetry) is accepted equally.
  - Potential adds -ROT_WEIGHT * rotation angle to the nearer of target / twin.
  - Gates: waypoint switch needs position < PRE_TOL and angle < PRE_ROT_TOL; phase-1 success needs
    distance < GRASP_TOL, horizontal < HORIZ_TOL (1.5 cm), angle < ROT_TOL and gripper opening >= GRIPPER_OPEN.
  - Observation 31-D: v3 layout + world-frame rotation-error vector (3) at 28:31. Mirror: for a
    reflection M = diag(-1,1,1) the error rotation maps to M R M, whose rotation vector is
    -M w = (w_x, -w_y, -w_z) (frame-convention flips D cancel in R_t R_ee^T; diag/v8_check.py).
"""
import argparse
import functools
import json
import time
from pathlib import Path

import numpy as np
import transforms3d as t3d
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
import gymnasium as gym

from robotwin_env import RoboTwinEnv
from phase1_train_v3 import CurriculumEnv, FULL_SPACE, PRE_TOL, GRASP_TOL, DESCENT_HORIZ, DISTURB_TOL
from phase1_train_v6 import MIRROR, mirror_obs, NormalizedPolicy

PRE_DIS = .1
ROT_WEIGHT = 1.          # potential per radian (position term is 2 per metre)
PRE_ROT_TOL = np.radians(20.)
ROT_TOL = np.radians(15.)  # expert pose is the target; planner-chosen expert tilts <= 8.6 deg
GRIPPER_OPEN = .8
# v3 used 1 cm. The target follows fp0 and the expert's fingers push the bottle ~1 cm while descending,
# so the expert ends 1.0-1.2 cm off horizontally yet lifts 12/12 (diag/v8_check_20261220/check.log).
HORIZ_TOL = .015
FLIP = np.array([0., 1., 0., 0.])  # 180 deg about the local x (approach) axis, wxyz
CONTACT_TO_GRASP = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)


def fast_grasp_pose(engine, arm):
    """choose_grasp_pose(pre_dis=0.1, target_dis=0) selection without choose_best_pose planning."""
    from envs._GLOBAL_CONFIGS import GRASP_DIRECTION_DIC
    from envs.utils.transforms import cal_quat_dis
    pref = engine.robot.get_grasp_perfect_direction(arm)
    top_key = 'top_down_little_left' if arm == 'right' else 'top_down_little_right'
    best = dict(top=(1e9, None), side=(1e9, None), mix=(1e9, None))
    for i, _ in engine.bottle.iter_contact_points():
        m = engine.bottle.get_contact_point(i, 'matrix')
        if m is None:
            continue
        g = m @ CONTACT_TO_GRASP
        p = g[:3, 3] + g[:3, :3] @ np.array([-0.12, 0., 0.])
        q = t3d.quaternions.mat2quat(g[:3, :3])
        top, side = cal_quat_dis(q, GRASP_DIRECTION_DIC[top_key]), cal_quat_dis(q, GRASP_DIRECTION_DIC[pref])
        for key, value in (('top', top), ('side', side), ('mix', .7 * top + .3 * side)):
            if value < best[key][0]:
                best[key] = (value, (p, q))
    for key in ('top', 'side'):
        if best[key][0] < .15:
            return best[key][1]
    return best['mix'][1]


def rotation_error(q_ee, targets):
    """Rotation vector (world frame) of R_t R_ee^T for the nearer target, and its angle."""
    r_ee = t3d.quaternions.quat2mat(q_ee)
    best = None
    for q_t in targets:
        r = t3d.quaternions.quat2mat(q_t) @ r_ee.T
        axis, angle = t3d.axangles.mat2axangle(r, unit_thresh=1e-5)
        vec, magnitude = np.asarray(axis, float) * float(angle), float(abs(angle))
        if best is None or magnitude < best[1]:
            best = (vec, magnitude)
    return best


class OrientEnv(CurriculumEnv):
    def __init__(self, phase, horizon, arm_only=False, rot_weight=ROT_WEIGHT):
        if phase != 1:
            raise ValueError('v8 defines phase 1 only')
        super().__init__(phase, horizon, arm_only)
        self.rot_weight = float(rot_weight)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (31,), np.float32)
        self._target_engine = None

    def _arm(self):
        return 'right' if self.engine.qpose_tag == 1 else 'left'

    def _ensure_targets(self):
        if self._target_engine is self.engine:
            return
        engine, arm = self.engine, self._arm()
        fp0 = np.asarray(engine.bottle.get_functional_point(0)[:3], float)
        p, q = fast_grasp_pose(engine, arm)
        rot = t3d.quaternions.quat2mat(q)
        self.grasp_off = np.asarray(p, float) - fp0
        self.pre_off = np.asarray(p, float) + rot @ np.array([-PRE_DIS, 0., 0.]) - fp0
        self.target_quats = (np.asarray(q, float), t3d.quaternions.qmult(q, FLIP))
        self._target_engine = engine

    def _target(self, bottle):
        self._ensure_targets()
        return bottle + (self.pre_off if self.waypoint == 0 else self.grasp_off)

    def _ee_pose(self):
        get = self.engine.robot.get_left_ee_pose if self.engine.qpose_tag == 0 else self.engine.robot.get_right_ee_pose
        return np.asarray(get(), float)

    def _rotation(self):
        self._ensure_targets()
        return rotation_error(self._ee_pose()[3:], self.target_quats)

    def _state(self):
        state, ee, bottle, side = super()._state()   # 28-D, uses self._target
        vec, _ = self._rotation()
        return np.concatenate([state, vec]).astype(np.float32), ee, bottle, side

    def _potential(self, ee, bottle, side):
        error = ee - self._target(bottle)
        value = -2. * min(float(np.linalg.norm(error)), 1.)
        if self.waypoint == 1:
            value -= 4. * max(float(np.linalg.norm(error[:2])) - DESCENT_HORIZ, 0.)
        return float(value - self.rot_weight * self._rotation()[1])

    def _gripper(self):
        return float(self.q[6] if self.engine.qpose_tag == 0 else self.q[13])

    def step(self, action):
        if self.arm_only:
            full = np.zeros(14, np.float32)
            offset = 0 if self.engine.qpose_tag == 0 else 7
            full[offset:offset + 7] = np.clip(np.asarray(action, np.float32), -1., 1.)
            action = full
        space, self.action_space = self.action_space, FULL_SPACE
        try:
            _, sparse, official_success, timeout, info = RoboTwinEnv.step(self, action)
        finally:
            self.action_space = space
        _, ee, bottle, side = self._state()
        angle = self._rotation()[1]
        switched = (self.waypoint == 0 and np.linalg.norm(ee - (bottle + self.pre_off)) < PRE_TOL
                    and angle < PRE_ROT_TOL)
        if switched:
            self.waypoint = 1
        obs = self._state()[0]
        grasp = bottle + self.grasp_off
        distance = float(np.linalg.norm(ee - grasp))
        horizontal = float(np.linalg.norm((ee - grasp)[:2]))
        gripper = self._gripper()
        disturbed = bool(np.linalg.norm(bottle[:2] - self.initial_xy) > DISTURB_TOL)
        reached = bool(self.waypoint == 1 and distance < GRASP_TOL and horizontal < HORIZ_TOL
                       and angle < ROT_TOL and gripper >= GRIPPER_OPEN)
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
            disturbed=disturbed, rot_deg=float(np.degrees(angle)), gripper=gripper)


def mirror_obs8(state):
    out = state.copy()
    out[:28] = mirror_obs(state[:28])
    out[29], out[30] = -state[29], -state[30]
    return out


class MirrorOrientEnv(OrientEnv):
    def _state(self):
        state, ee, bottle, side = super()._state()
        if side > 0:
            state = mirror_obs8(state)
        return state, ee, bottle, side

    def step(self, action):
        if self.engine.qpose_tag == 1:
            a = np.array(action, np.float32, copy=True)
            a[:6] *= MIRROR
            action = a
        return super().step(action)


def make_env(horizon, arm_only=True, rot_weight=ROT_WEIGHT):
    if not arm_only:
        raise ValueError('mirror canonicalisation needs --arm-only')
    return MirrorOrientEnv(1, horizon, True, rot_weight)


KEYS = ('step', 'stage_success', 'official_success', 'distance', 'horizontal', 'rot_deg', 'gripper',
        'bottle_height', 'waypoint', 'disturbed')


def evaluate(model, env, count, base=1_000_000):
    rows, skipped = [], []
    for seed in range(base, base + 10 * count):
        try:
            obs, _ = env.reset(seed=seed)
        except Exception as error:
            if type(error).__name__ != 'UnStableError':
                raise
            skipped.append(seed)
            continue
        done = truncated = False
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, truncated, info = env.step(action)
        rows.append(dict(seed=seed, side=int(env.engine.qpose_tag), **{k: info[k] for k in KEYS}))
        if len(rows) == count:
            break
    if len(rows) != count:
        raise RuntimeError(f'Only {len(rows)} stable evaluation layouts of {count}; skipped {skipped}')
    return dict(stage_success_rate=float(np.mean([r['stage_success'] for r in rows])),
                official_success_rate=float(np.mean([r['official_success'] for r in rows])),
                evaluations=rows, unstable_seeds=skipped)


class CurveCallback(BaseCallback):
    def __init__(self, env, normalizer, every, count, path):
        super().__init__()
        self.env, self.normalizer, self.every, self.count, self.path = env, normalizer, every, count, path
        self.next = every

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            r = evaluate(NormalizedPolicy(self.model, self.normalizer), self.env, self.count, base=1_500_000)
            rows = r['evaluations']
            row = dict(step=self.num_timesteps, stage_success_rate=r['stage_success_rate'],
                       mean_final_distance=float(np.mean([e['distance'] for e in rows])),
                       mean_rot_deg=float(np.mean([e['rot_deg'] for e in rows])),
                       reached_waypoint1=float(np.mean([e['waypoint'] == 1 for e in rows])),
                       disturbed=float(np.mean([e['disturbed'] for e in rows])))
            with open(self.path, 'a') as f:
                f.write(json.dumps(row) + '\n')
            print('CURVE', json.dumps(row), flush=True)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=400000)
    parser.add_argument('--n-envs', type=int, default=8)
    parser.add_argument('--rollout-total', type=int, default=2048, help='env steps per PPO update, all envs')
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--horizon', type=int, default=160)
    parser.add_argument('--eval', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log-std-init', type=float, default=-1.2)  # std ~0.30
    parser.add_argument('--eval-every', type=int, default=20000)
    parser.add_argument('--curve-eval', type=int, default=10)
    # 1.0 (first runs): two of three seeds rotate in place and never approach (diag/v8_rollout.py).
    parser.add_argument('--rot-weight', type=float, default=ROT_WEIGHT)
    args = parser.parse_args()
    n_steps = args.rollout_total // args.n_envs
    if n_steps * args.n_envs != args.rollout_total or (args.rollout_total % args.batch):
        parser.error('rollout-total must be divisible by n-envs and by batch')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(dict(vars(args), ROT_WEIGHT=args.rot_weight,
                                                     PRE_ROT_TOL_deg=float(np.degrees(PRE_ROT_TOL)),
                                                     ROT_TOL_deg=float(np.degrees(ROT_TOL)), HORIZ_TOL=HORIZ_TOL,
                                                     GRIPPER_OPEN=GRIPPER_OPEN), default=str, indent=2))
    phase_dir = out / 'phase1'
    phase_dir.mkdir()
    venv = make_vec_env(functools.partial(make_env, args.horizon, True, args.rot_weight), n_envs=args.n_envs, seed=args.seed,
                        vec_env_cls=SubprocVecEnv, vec_env_kwargs=dict(start_method='spawn'))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10., gamma=.99)
    eval_env = make_env(args.horizon, True, args.rot_weight)
    try:
        model = PPO('MlpPolicy', venv, n_steps=n_steps, batch_size=args.batch, learning_rate=args.lr,
                    seed=args.seed, device='cpu', verbose=1, policy_kwargs=dict(log_std_init=args.log_std_init))
        before = model.policy.parameters_to_vector().copy()
        callbacks = [
            CheckpointCallback(max(1, 20480 // args.n_envs), str(phase_dir / 'checkpoints'), save_vecnormalize=True),
            CurveCallback(eval_env, venv, args.eval_every, args.curve_eval, phase_dir / 'curve.jsonl'),
        ]
        print(f'v8 (orientation-aware, mirrored) phase 1: {args.steps} steps, {args.n_envs} envs x {n_steps}', flush=True)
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
                      **evaluate(NormalizedPolicy(restored, venv), eval_env, args.eval))
        (phase_dir / 'evaluation.json').write_text(json.dumps(result, indent=2))
        (out / 'summary.json').write_text(json.dumps([result], indent=2))
        print(json.dumps(result), flush=True)
    finally:
        venv.close()
        eval_env.close()


if __name__ == '__main__':
    main()
