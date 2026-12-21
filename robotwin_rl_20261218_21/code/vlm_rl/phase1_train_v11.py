"""Phase-1 PPO, v11 = v10 (v9 ee-delta + optional start curriculum / descent weight) plus a horizontal-centering
term at the descent waypoint that matches the success gate.

Why (diag/hover_probe.py, HOVER_VERTICAL=1, 2026-12-21): the hovering v9 policies sit 1.6-3.3 cm horizontally off
the grasp pose. The v8 potential at waypoint 1 has a FREE horizontal slack of DESCENT_HORIZ = 3 cm
(-4 * max(horiz - 0.03, 0), inherited from v3), while the v8 success gate needs horiz < HORIZ_TOL = 1.5 cm.
A straight-down scripted descent from the hover pose passes the gate in only 5/19 layouts (the offset stays),
a descent that also corrects x-y passes in 25/28. Inside the slack, centering is rewarded only through the
total-distance term, whose horizontal gradient at 10 cm height is ~h/d * 2 = ~0.5 per metre: centering by 1 cm
is worth ~0.005, so the policy never learns to centre and the +1 gate reward is never seen.

Change (command-line, defaults = v10 = v9): at waypoint 1 the horizontal term becomes
  -horiz_weight * max(horiz - horiz_slack, 0)          (v8/v9/v10: weight 4, slack 0.03)
Recommended: --horiz-weight 10 --horiz-slack 0 together with v10's --descent-weight 10.
Gates, observation, actions and the switch bonus are unchanged.
"""
import argparse
import functools
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

import phase1_train_v3 as v3
import phase1_train_v8 as v8
import phase1_train_v9 as v9
import phase1_train_v10 as v10
from phase1_train_v6 import NormalizedPolicy

BASE_HORIZ_WEIGHT, BASE_HORIZ_SLACK = 4., v3.DESCENT_HORIZ


class CenteringEnv(v10.CurriculumEEDeltaEnv):
    def __init__(self, phase, horizon, arm_only=True, rot_weight=v9.ROT_WEIGHT, start_prob=0., descent_weight=2.,
                 horiz_weight=BASE_HORIZ_WEIGHT, horiz_slack=BASE_HORIZ_SLACK):
        super().__init__(phase, horizon, True, rot_weight, start_prob, descent_weight)
        self.horiz_weight, self.horiz_slack = float(horiz_weight), float(horiz_slack)

    def _potential(self, ee, bottle, side):
        value = super()._potential(ee, bottle, side)
        if self.waypoint == 1:
            h = float(np.linalg.norm((ee - self._target(bottle))[:2]))
            value += BASE_HORIZ_WEIGHT * max(h - BASE_HORIZ_SLACK, 0.)        # remove the v8 term
            value -= self.horiz_weight * max(h - self.horiz_slack, 0.)        # add the gate-matched term
        return value


def make_env(horizon, arm_only=True, rot_weight=v9.ROT_WEIGHT, start_prob=0., descent_weight=2.,
             horiz_weight=BASE_HORIZ_WEIGHT, horiz_slack=BASE_HORIZ_SLACK):
    return CenteringEnv(1, horizon, True, rot_weight, start_prob, descent_weight, horiz_weight, horiz_slack)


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
    parser.add_argument('--rot-weight', type=float, default=v9.ROT_WEIGHT)
    parser.add_argument('--start-prob', type=float, default=0.)
    parser.add_argument('--descent-weight', type=float, default=v10.BASE_DESCENT_WEIGHT)
    parser.add_argument('--horiz-weight', type=float, default=BASE_HORIZ_WEIGHT)
    parser.add_argument('--horiz-slack', type=float, default=BASE_HORIZ_SLACK)
    args = parser.parse_args()
    n_steps = args.rollout_total // args.n_envs
    if n_steps * args.n_envs != args.rollout_total or (args.rollout_total % args.batch):
        parser.error('rollout-total must be divisible by n-envs and by batch')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(dict(
        vars(args), ACTION='ee_delta', VERSION='v11', POS_STEP=v9.POS_STEP, ROT_STEP=v9.ROT_STEP,
        ROT_WEIGHT=args.rot_weight, START_PROB=args.start_prob, DESCENT_WEIGHT=args.descent_weight,
        HORIZ_WEIGHT=args.horiz_weight, HORIZ_SLACK=args.horiz_slack,
        PRE_ROT_TOL_deg=float(np.degrees(v8.PRE_ROT_TOL)), ROT_TOL_deg=float(np.degrees(v8.ROT_TOL)),
        HORIZ_TOL=v8.HORIZ_TOL, GRIPPER_OPEN=v8.GRIPPER_OPEN), default=str, indent=2))
    phase_dir = out / 'phase1'
    phase_dir.mkdir()
    env_args = (args.horizon, True, args.rot_weight, args.start_prob, args.descent_weight, args.horiz_weight,
                args.horiz_slack)
    venv = make_vec_env(functools.partial(make_env, *env_args), n_envs=args.n_envs, seed=args.seed,
                        vec_env_cls=SubprocVecEnv, vec_env_kwargs=dict(start_method='spawn'))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10., gamma=.99)
    eval_env = make_env(*env_args)
    try:
        model = PPO('MlpPolicy', venv, n_steps=n_steps, batch_size=args.batch, learning_rate=args.lr,
                    seed=args.seed, device='cpu', verbose=1, policy_kwargs=dict(log_std_init=args.log_std_init))
        before = model.policy.parameters_to_vector().copy()
        callbacks = [
            CheckpointCallback(max(1, 20480 // args.n_envs), str(phase_dir / 'checkpoints'), save_vecnormalize=True),
            v8.CurveCallback(eval_env, venv, args.eval_every, args.curve_eval, phase_dir / 'curve.jsonl'),
        ]
        print(f'v11 (start_prob {args.start_prob}, descent_weight {args.descent_weight}, horiz_weight '
              f'{args.horiz_weight}, horiz_slack {args.horiz_slack}) phase 1: {args.steps} steps', flush=True)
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
