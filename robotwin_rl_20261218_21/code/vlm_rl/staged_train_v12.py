"""Full adjust_bottle task, ONE PPO policy trained from scratch with a STAGED REWARD (the "v7 staged reward" plan;
renamed v12 so it is not confused with Codex's phase2_train_v7.py, which warm-starts a separate phase-2 policy).

Stages inside one episode (stage index is part of the observation; it only moves forward):
  0 approach   v11 reward (expert grasp pose with orientation, pre-grasp waypoint, descent weight / gate-matched
               horizontal centring). Advances on the v8 phase-1 gate (dist < 2 cm, horiz < 1.5 cm, rot < 15 deg,
               gripper >= 0.8)                                                           bonus +1.0
  1 close      potential -HOLD_W * dist(ee, grasp pose) - GRIP_W * gripper_command.
               Advances when the gripper command <= CLOSE_DONE with gripper-bottle contact  bonus +0.5
  2 lift       potential LIFT_W * clip(fp0 rise, 0, LIFT_CAP) - GRIP_W * gripper_command.
               Advances when fp0 has risen >= LIFT_DONE with contact                    bonus +0.5
  3 transport  potential -GOAL_W * |fp0 - goal| - GRIP_W * gripper_command, goal = the official place target of
               functional point 0 (load_actors: (-0.25 | +0.25, -0.12, 0.95)).
Official success (fp0 x beyond -0.15 / +0.15 outward and z > 0.9) -> +3, terminal.
Failures (terminal, -1): stage 0 bottle pushed > 3 cm (as phase 1); stage 1 gripper command <= MISS_GRIP with no
contact (closed on air); stage >= 2 contact lost with fp0 rise < DROP_H (dropped).
Within a stage the reward is the potential difference; on a stage change it is the fixed bonus (as the v3-v11
waypoint switch). Per-step cost -0.002.

Gripper: unlike v9 (next opening = measured opening + 0.1 a6), the gripper keeps its own COMMAND
(command += 0.1 a6, clipped). With the measured opening, a closed-on-bottle gripper (fingers blocked at the bottle
width) would be re-commanded at its blocked opening every step and lose its squeeze.
Actions: v9 ee-delta (translation 1 cm, rotation 0.05 rad, gripper 0.1 per unit), mirrored right side.
Observation: v8 31-D (mirrored) + stage one-hot (4) + gripper command + contact flag + (goal - fp0) (x mirrored)
+ fp0 rise = 41-D.
"""
import argparse
import functools
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import transforms3d as t3d
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from robotwin_env import read
import phase1_train_v8 as v8
import phase1_train_v9 as v9
import phase1_train_v11 as v11
from phase1_train_v6 import NormalizedPolicy

GOAL = {-1.: np.array([-.25, -.12, .95]), 1.: np.array([.25, -.12, .95])}
CLOSE_DONE, MISS_GRIP = .2, .05
LIFT_DONE, LIFT_CAP, DROP_H = .08, .12, .03
HOLD_W, GRIP_W, LIFT_W, GOAL_W = 10., 1., 10., 4.
BONUS = {1: 1., 2: .5, 3: .5}
SUCCESS_REWARD = 3.
N_EXTRA = 10
STAGES = ('approach', 'close', 'lift', 'transport')


class StagedEnv(v11.CenteringEnv):
    def __init__(self, horizon, rot_weight=v9.ROT_WEIGHT, descent_weight=10., horiz_weight=10., horiz_slack=0.):
        super().__init__(1, horizon, True, rot_weight, 0., descent_weight, horiz_weight, horiz_slack)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (31 + N_EXTRA,), np.float32)
        self.stage, self.max_stage, self.grip_cmd = 0, 0, 1.
        self.initial_height, self.initial_xy = 0., np.zeros(2)
        self.failure = None

    def _contacts(self):
        return len(self.engine.get_gripper_actor_contact_position(self.engine.bottle.get_name()))

    def _state(self):
        state, ee, bottle, side = super()._state()        # 31-D, already mirrored to the left-arm frame
        goal = GOAL[side] - bottle
        if side > 0:
            goal[0] = -goal[0]
        onehot = np.zeros(4)
        onehot[self.stage] = 1.
        extra = np.concatenate([onehot, [self.grip_cmd, float(self._contacts() > 0)], goal,
                                [bottle[2] - self.initial_height]])
        return np.concatenate([state, extra]).astype(np.float32), ee, bottle, side

    def _potential(self, ee, bottle, side):
        if self.stage == 0:
            return super()._potential(ee, bottle, side)
        if self.stage == 1:
            d = min(float(np.linalg.norm(ee - (bottle + self.grasp_off))), 1.)
            return -HOLD_W * d - GRIP_W * self.grip_cmd
        if self.stage == 2:
            return LIFT_W * float(np.clip(bottle[2] - self.initial_height, 0., LIFT_CAP)) - GRIP_W * self.grip_cmd
        return -GOAL_W * min(float(np.linalg.norm(GOAL[side] - bottle)), 1.) - GRIP_W * self.grip_cmd

    def reset(self, *, seed=None, options=None):
        self.stage, self.max_stage, self.grip_cmd, self.failure = 0, 0, 1., None
        _, info = super().reset(seed=seed, options=options)
        self.grip_cmd = float(self._gripper())
        obs, ee, bottle, side = self._state()
        self.potential = self._potential(ee, bottle, side)
        return obs, info

    def step(self, action):
        if self.engine is None or self.done:
            raise gym.error.ResetNeeded('reset required')
        a = self._world_action(action)
        ik = self._ik()
        ee = self._ee_pose()
        dr = a[3:6].astype(float) * v9.ROT_STEP
        angle = float(np.linalg.norm(dr))
        rot = t3d.axangles.axangle2mat(dr / angle, angle) if angle > 1e-9 else np.eye(3)
        target_ee = v9.pose_matrix(ee[:3] + a[:3].astype(float) * v9.POS_STEP, np.array([1., 0, 0, 0]))
        target_ee[:3, :3] = rot @ t3d.quaternions.quat2mat(ee[3:])
        q_arm, ok = ik.solve(target_ee @ np.linalg.inv(self.link_to_ee))
        self.ik_fails += int(not ok)
        e = self.engine
        off = 0 if e.qpose_tag == 0 else 7
        self.grip_cmd = float(np.clip(self.grip_cmd + .1 * a[6], 0., 1.))
        target = self.q.copy()
        target[off:off + 6] = q_arm
        target[off + 6] = self.grip_cmd
        e.take_action(target, action_type='qpos')
        self.q, self.rgb = read(e)
        official = bool(e.eval_success)
        timeout = not official and bool(e.take_action_cnt >= e.step_lim)
        info = dict(is_success=official, layout=self.layout, target=target, step=e.take_action_cnt)
        return self._finish_staged(official, timeout, info)

    def _finish_staged(self, official, timeout, info):
        _, ee, bottle, side = self._state()
        angle = self._rotation()[1]
        contact = self._contacts() > 0
        rise = float(bottle[2] - self.initial_height)
        switched = False
        if (self.stage == 0 and self.waypoint == 0 and np.linalg.norm(ee - (bottle + self.pre_off)) < v8.PRE_TOL
                and angle < v8.PRE_ROT_TOL):
            self.waypoint, switched = 1, True
        grasp = bottle + self.grasp_off
        distance = float(np.linalg.norm(ee - grasp))
        horizontal = float(np.linalg.norm((ee - grasp)[:2]))
        gripper = self._gripper()
        before = self.stage
        if (self.stage == 0 and self.waypoint == 1 and distance < v8.GRASP_TOL and horizontal < v8.HORIZ_TOL
                and angle < v8.ROT_TOL and gripper >= v8.GRIPPER_OPEN):
            self.stage = 1
        elif self.stage == 1 and self.grip_cmd <= CLOSE_DONE and contact:
            self.stage = 2
        elif self.stage == 2 and rise >= LIFT_DONE and contact:
            self.stage = 3
        advanced = self.stage != before
        failure = None
        if self.stage == 0 and np.linalg.norm(bottle[:2] - self.initial_xy) > v8.DISTURB_TOL:
            failure = 'disturbed'
        elif self.stage == 1 and self.grip_cmd <= MISS_GRIP and not contact:
            failure = 'missed'
        elif self.stage >= 2 and not contact and rise < DROP_H:
            failure = 'dropped'
        if official:
            failure = None
        self.failure = failure
        terminal = bool(official or failure)
        truncated = bool(not terminal and (timeout or info['step'] >= self.horizon))
        self.done = terminal or truncated
        potential = self._potential(ee, bottle, side)
        if switched:
            shaped = .5
        elif advanced:
            shaped = BONUS[self.stage]
        else:
            shaped = potential - self.potential
        reward = shaped - .002 + SUCCESS_REWARD * float(official) - float(failure is not None)
        self.potential = potential
        self.max_stage = max(self.max_stage, self.stage)
        obs = self._state()[0]
        return obs, reward, terminal, truncated, dict(
            info, official_success=official, stage=self.stage, max_stage=self.max_stage, failure=failure,
            waypoint=self.waypoint, distance=distance, horizontal=horizontal, rot_deg=float(np.degrees(angle)),
            gripper=gripper, grip_cmd=self.grip_cmd, contact=bool(contact), rise=rise,
            goal_dist=float(np.linalg.norm(GOAL[side] - bottle)), ik_fails=self.ik_fails)


def make_env(horizon, rot_weight=v9.ROT_WEIGHT, descent_weight=10., horiz_weight=10., horiz_slack=0.):
    return StagedEnv(horizon, rot_weight, descent_weight, horiz_weight, horiz_slack)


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
        rows.append(dict(seed=seed, side=int(env.engine.qpose_tag), max_stage=int(info['max_stage']),
                         official_success=bool(info['official_success']), failure=info['failure'],
                         step=int(info['step']), rise=info['rise'], goal_dist=info['goal_dist']))
        if len(rows) == count:
            break
    if len(rows) != count:
        raise RuntimeError(f'Only {len(rows)} stable evaluation layouts of {count}; skipped {skipped}')
    return dict(official_success_rate=float(np.mean([r['official_success'] for r in rows])),
                reached={STAGES[k]: float(np.mean([r['max_stage'] >= k for r in rows])) for k in range(1, 4)},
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
            row = dict(step=self.num_timesteps, official_success_rate=r['official_success_rate'], **{
                f'reached_{k}': v for k, v in r['reached'].items()},
                mean_goal_dist=float(np.mean([e['goal_dist'] for e in rows])),
                failures={f: sum(e['failure'] == f for e in rows) for f in ('disturbed', 'missed', 'dropped')})
            with open(self.path, 'a') as f:
                f.write(json.dumps(row) + '\n')
            print('CURVE', json.dumps(row), flush=True)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=1500000)
    parser.add_argument('--n-envs', type=int, default=8)
    parser.add_argument('--rollout-total', type=int, default=2048)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--horizon', type=int, default=250)
    parser.add_argument('--eval', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log-std-init', type=float, default=-1.2)
    parser.add_argument('--eval-every', type=int, default=40000)
    parser.add_argument('--curve-eval', type=int, default=10)
    parser.add_argument('--rot-weight', type=float, default=v9.ROT_WEIGHT)
    parser.add_argument('--descent-weight', type=float, default=10.)
    parser.add_argument('--horiz-weight', type=float, default=10.)
    parser.add_argument('--horiz-slack', type=float, default=0.)
    args = parser.parse_args()
    n_steps = args.rollout_total // args.n_envs
    if n_steps * args.n_envs != args.rollout_total or (args.rollout_total % args.batch):
        parser.error('rollout-total must be divisible by n-envs and by batch')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(dict(
        vars(args), ACTION='ee_delta', VERSION='staged_v12', TASK='full adjust_bottle', POS_STEP=v9.POS_STEP,
        ROT_STEP=v9.ROT_STEP, ROT_WEIGHT=args.rot_weight, GOAL={str(k): v.tolist() for k, v in GOAL.items()},
        CLOSE_DONE=CLOSE_DONE, MISS_GRIP=MISS_GRIP, LIFT_DONE=LIFT_DONE, LIFT_CAP=LIFT_CAP, DROP_H=DROP_H,
        HOLD_W=HOLD_W, GRIP_W=GRIP_W, LIFT_W=LIFT_W, GOAL_W=GOAL_W, BONUS=BONUS, SUCCESS_REWARD=SUCCESS_REWARD,
        HORIZ_TOL=v8.HORIZ_TOL, GRIPPER_OPEN=v8.GRIPPER_OPEN), default=str, indent=2))
    run_dir = out / 'staged'
    run_dir.mkdir()
    env_args = (args.horizon, args.rot_weight, args.descent_weight, args.horiz_weight, args.horiz_slack)
    venv = make_vec_env(functools.partial(make_env, *env_args), n_envs=args.n_envs, seed=args.seed,
                        vec_env_cls=SubprocVecEnv, vec_env_kwargs=dict(start_method='spawn'))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10., gamma=.99)
    eval_env = make_env(*env_args)
    try:
        model = PPO('MlpPolicy', venv, n_steps=n_steps, batch_size=args.batch, learning_rate=args.lr,
                    seed=args.seed, device='cpu', verbose=1, policy_kwargs=dict(log_std_init=args.log_std_init))
        before = model.policy.parameters_to_vector().copy()
        callbacks = [
            CheckpointCallback(max(1, 40960 // args.n_envs), str(run_dir / 'checkpoints'), save_vecnormalize=True),
            CurveCallback(eval_env, venv, args.eval_every, args.curve_eval, run_dir / 'curve.jsonl'),
        ]
        print(f'staged v12 (full task, one policy): {args.steps} steps', flush=True)
        start = time.monotonic()
        model.learn(args.steps, callback=callbacks)
        elapsed = time.monotonic() - start
        after = model.policy.parameters_to_vector()
        if not np.isfinite(after).all() or np.array_equal(before, after):
            raise RuntimeError('PPO weights are non-finite or unchanged')
        model.save(run_dir / 'policy.zip')
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        restored = PPO.load(run_dir / 'policy.zip', device='cpu')
        np.testing.assert_array_equal(after, restored.policy.parameters_to_vector())
        result = dict(steps=model.num_timesteps, training_seconds=elapsed,
                      **evaluate(NormalizedPolicy(restored, venv), eval_env, args.eval))
        (run_dir / 'evaluation.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    finally:
        venv.close()
        eval_env.close()


if __name__ == '__main__':
    main()
