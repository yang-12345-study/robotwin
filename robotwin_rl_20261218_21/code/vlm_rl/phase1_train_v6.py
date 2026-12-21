"""Phase-1 PPO, v6 = v4 PPO + left/right mirror canonicalisation (base env: v4 or v5).

Per-side evaluation (diag/eval_side.py) showed one policy often learns only one side, because the
same 7-D output drives either the left or the right arm. Mirror map measured by kinematics
(diag/mirror_signs.py, diag/mirror_orient.py): right_joint = MIRROR * left_joint with
MIRROR = (-1, 1, 1, 1, -1, -1) (ee position error <= 2 mm, orientation 0.045 Frobenius), gripper
unchanged. Right-side episodes are presented to the policy as left-side episodes: arms swapped and
sign-mapped, x coordinates negated, side features fixed to the left value; the canonical action is
mapped back with the same signs. Rewards and gates are computed in the world frame, unchanged.

v5 docstring follows.

v4 (seed 0) reached the pre-grasp waypoint in 80-100% of evaluations from 100k steps, but the
final grasp gate passed only 0-60% and 0-80% of episodes were terminated for pushing the bottle
more than 3 cm. v5 changes only the descent (waypoint 1):
  - joint deltas of the arm scaled by DESCENT_ACTION_SCALE (0.04 rad -> 0.016 rad per step)
  - continuous bottle-displacement penalty beyond 1 cm (expert peak 1.5 cm, diag/disturb_trace.py)
  - continuous horizontal-alignment term while descending
Gates (PRE_TOL, GRASP_TOL, HORIZ_TOL, DISTURB_TOL) are unchanged from v3.

v4 docstring follows.

Environment is identical to v3 (phase1_train_v3.CurriculumEnv: two waypoints, disturbance
termination, arm-only option). Only the PPO setup changes, because v1-v3 used one env with a
128-step rollout (shorter than one 160-step episode), clip_fraction ~0.4 and learning that
appeared and then vanished:
  - N parallel simulators (SubprocVecEnv), n_steps per env so each update sees >= 2048 steps
  - batch 256, learning rate 1e-4
  - VecNormalize on observations and rewards (stats saved next to the policy)
"""
import argparse
import functools
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from phase1_train_v3 import CurriculumEnv, evaluate, GRASP_OFFSET

MIRROR = np.array([-1., 1., 1., 1., -1., -1.], np.float32)


def mirror_obs(state):
    # v3 layout: q14 | bottle 14:17 | ee 17:20 | target-ee 20:23 | waypoint 23 | side 24 | .25 side 25 | phase 26 | 1 27
    out = state.copy()
    q = state[:14]
    out[0:6], out[6] = MIRROR * q[7:13], q[13]
    out[7:13], out[13] = MIRROR * q[0:6], q[6]
    for x in (14, 17, 20):
        out[x] = -state[x]
    out[24], out[25] = -1., -.25
    return out


class MirrorMixin:
    def _state(self):
        state, ee, bottle, side = super()._state()
        if side > 0:
            state = mirror_obs(state)
        return state, ee, bottle, side

    def step(self, action):
        if self.engine.qpose_tag == 1:
            a = np.array(action, np.float32, copy=True)
            a[:6] *= MIRROR
            action = a
        return super().step(action)

DESCENT_ACTION_SCALE = .4
DISP_FREE = .01
DISP_WEIGHT = 10.
HORIZ_WEIGHT = 3.


class DescentEnv(CurriculumEnv):
    def step(self, action):
        if self.waypoint == 1:
            a = np.array(action, np.float32, copy=True)
            joints = [slice(0, 6)] if self.arm_only else [slice(0, 6), slice(7, 13)]
            for j in joints:  # gripper channels (6, 13) keep full range
                a[j] *= DESCENT_ACTION_SCALE
            action = a
        return super().step(action)

    def _potential(self, ee, bottle, side):
        value = super()._potential(ee, bottle, side)
        if self.phase == 1:
            displacement = float(np.linalg.norm(bottle[:2] - self.initial_xy))
            value -= DISP_WEIGHT * max(displacement - DISP_FREE, 0.)
        if self.waypoint == 1:
            value -= HORIZ_WEIGHT * float(np.linalg.norm((ee - (bottle + GRASP_OFFSET))[:2]))
        return value


class MirrorV4Env(MirrorMixin, CurriculumEnv):
    pass


class MirrorV5Env(MirrorMixin, DescentEnv):
    pass


def make_env(horizon, arm_only, base='v5'):
    if not arm_only:
        raise ValueError('mirror canonicalisation needs --arm-only')
    return (MirrorV5Env if base == 'v5' else MirrorV4Env)(1, horizon, arm_only)


class NormalizedPolicy:
    """Deterministic evaluation on a raw env using the training observation statistics."""
    def __init__(self, model, normalizer):
        self.model, self.normalizer = model, normalizer

    def predict(self, obs, deterministic=True):
        return self.model.predict(self.normalizer.normalize_obs(obs), deterministic=deterministic)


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
                       reached_waypoint1=float(np.mean([e['waypoint'] == 1 for e in rows])),
                       disturbed=float(np.mean([e['disturbed'] for e in rows])))
            with open(self.path, 'a') as f:
                f.write(json.dumps(row) + '\n')
            print('CURVE', json.dumps(row), flush=True)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=200000)
    parser.add_argument('--n-envs', type=int, default=4)
    parser.add_argument('--rollout-total', type=int, default=2048, help='env steps per PPO update, all envs')
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--horizon', type=int, default=160)
    parser.add_argument('--eval', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--arm-only', action='store_true')
    parser.add_argument('--base', choices=['v4', 'v5'], default='v5')
    parser.add_argument('--log-std-init', type=float, default=-1.2)  # std ~0.30
    parser.add_argument('--use-sde', action='store_true')
    parser.add_argument('--eval-every', type=int, default=20000)
    parser.add_argument('--curve-eval', type=int, default=5)
    args = parser.parse_args()
    n_steps = args.rollout_total // args.n_envs
    if n_steps * args.n_envs != args.rollout_total or (args.rollout_total % args.batch):
        parser.error('rollout-total must be divisible by n-envs and by batch')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(vars(args), default=str, indent=2))
    phase_dir = out / 'phase1'
    phase_dir.mkdir()

    venv = make_vec_env(functools.partial(make_env, args.horizon, args.arm_only, args.base), n_envs=args.n_envs,
                        seed=args.seed, vec_env_cls=SubprocVecEnv,
                        vec_env_kwargs=dict(start_method='spawn'))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10., gamma=.99)
    eval_env = make_env(args.horizon, args.arm_only, args.base)
    try:
        model = PPO('MlpPolicy', venv, n_steps=n_steps, batch_size=args.batch, learning_rate=args.lr,
                    seed=args.seed, device='cpu', verbose=1, use_sde=args.use_sde,
                    policy_kwargs=dict(log_std_init=args.log_std_init))
        before = model.policy.parameters_to_vector().copy()
        callbacks = [
            CheckpointCallback(max(1, 20480 // args.n_envs), str(phase_dir / 'checkpoints'),
                               save_vecnormalize=True),
            CurveCallback(eval_env, venv, args.eval_every, args.curve_eval, phase_dir / 'curve.jsonl'),
        ]
        print(f'v6 ({args.base} env, mirrored) phase 1: {args.steps} steps, {args.n_envs} envs x {n_steps} = {args.rollout_total} per update',
              flush=True)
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
