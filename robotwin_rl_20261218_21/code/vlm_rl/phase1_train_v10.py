"""Phase-1 PPO, v10 = v9 (ee-delta actions, orientation-aware targets / gates / 31-D obs, mirrored) plus one of
two fixes for the pre-grasp HOVER found after v9 (diag/hover_probe.py, 2026-12-21):

  v9, 3 seeds x 400k: every policy reaches the pre-grasp waypoint (waypoint-1 rate 0.9-1.0) with the gripper
  fully open and rotation ~3 deg, then hovers ~10 cm above the grasp pose with |a_z| ~0.02 until timeout
  (stage success 0/10). From those hover poses a SCRIPTED straight descent passes the v8 gate and the
  close-and-lift tail lifts the bottle in 25/28 layouts: the hover pose is a good pre-grasp; the policy just
  never discovers the 10 cm descent (one v8 seed found it only after 540k steps).

Fixes (command-line, default off = exactly v9):
  --start-prob p      start-state curriculum: on a TRAINING reset, with probability p the scripted v9_check
                      controller (canonical obs -> clip((target - ee) / POS_STEP), clip(rot_err / ROT_STEP),
                      gripper open) drives the arm until the waypoint switch, then the policy takes over for
                      the rest of the same episode (same horizon / step counter). Evaluation seeds
                      (1M-2M) never use it, so curves and final evaluations start from the home pose as before.
  --descent-weight w  steeper potential while at waypoint 1: distance term -w * min(dist, 1) instead of
                      -2 * min(dist, 1) (v8/v9 value 2). The switch-step reward stays the fixed 0.5 bonus.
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

import phase1_train_v8 as v8
import phase1_train_v9 as v9
from phase1_train_v6 import NormalizedPolicy

BASE_DESCENT_WEIGHT = 2.


def scripted_action(obs):
    a = np.zeros(7, np.float32)
    a[:3] = np.clip(obs[20:23] / v9.POS_STEP, -1, 1)
    a[3:6] = np.clip(obs[28:31] / v9.ROT_STEP, -1, 1)
    a[6] = 1.
    return a


class CurriculumEEDeltaEnv(v9.MirrorEEDeltaEnv):
    def __init__(self, phase, horizon, arm_only=True, rot_weight=v9.ROT_WEIGHT, start_prob=0., descent_weight=2.):
        super().__init__(phase, horizon, True, rot_weight)
        self.start_prob, self.descent_weight = float(start_prob), float(descent_weight)
        self.assisted = False

    def _potential(self, ee, bottle, side):
        value = super()._potential(ee, bottle, side)
        if self.waypoint == 1 and self.descent_weight != BASE_DESCENT_WEIGHT:
            d = min(float(np.linalg.norm(ee - self._target(bottle))), 1.)
            value -= (self.descent_weight - BASE_DESCENT_WEIGHT) * d
        return value

    def _scripted_prefix(self, obs):
        for _ in range(self.horizon):
            obs, _, term, trunc, _ = self.step(scripted_action(obs))
            if term or trunc:
                return None
            if self.waypoint == 1:
                return obs
        return None

    def reset(self, *, seed=None, options=None):
        evaluation = seed is not None and 1_000_000 <= seed < 2_000_000
        obs, info = super().reset(seed=seed, options=options)
        self.assisted = False
        if evaluation or self.start_prob <= 0 or self.np_random.random() >= self.start_prob:
            return obs, info
        for _ in range(5):
            handed = self._scripted_prefix(obs)
            if handed is not None:
                self.assisted = True
                return handed, info
            obs, info = super().reset(seed=None, options=options)   # prefix failed: fresh random layout
        return obs, info

    def _finish(self, *args, **kwargs):
        out = super()._finish(*args, **kwargs)
        out[4]['assisted'] = self.assisted
        return out


def make_env(horizon, arm_only=True, rot_weight=v9.ROT_WEIGHT, start_prob=0., descent_weight=2.):
    return CurriculumEEDeltaEnv(1, horizon, True, rot_weight, start_prob, descent_weight)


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
    parser.add_argument('--descent-weight', type=float, default=BASE_DESCENT_WEIGHT)
    args = parser.parse_args()
    n_steps = args.rollout_total // args.n_envs
    if n_steps * args.n_envs != args.rollout_total or (args.rollout_total % args.batch):
        parser.error('rollout-total must be divisible by n-envs and by batch')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(dict(
        vars(args), ACTION='ee_delta', VERSION='v10', POS_STEP=v9.POS_STEP, ROT_STEP=v9.ROT_STEP,
        ROT_WEIGHT=args.rot_weight, START_PROB=args.start_prob, DESCENT_WEIGHT=args.descent_weight,
        PRE_ROT_TOL_deg=float(np.degrees(v8.PRE_ROT_TOL)), ROT_TOL_deg=float(np.degrees(v8.ROT_TOL)),
        HORIZ_TOL=v8.HORIZ_TOL, GRIPPER_OPEN=v8.GRIPPER_OPEN), default=str, indent=2))
    phase_dir = out / 'phase1'
    phase_dir.mkdir()
    venv = make_vec_env(functools.partial(make_env, args.horizon, True, args.rot_weight, args.start_prob,
                                          args.descent_weight),
                        n_envs=args.n_envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
                        vec_env_kwargs=dict(start_method='spawn'))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10., gamma=.99)
    # Evaluation env: same reward (for logging only); evaluation seeds never use the start curriculum.
    eval_env = make_env(args.horizon, True, args.rot_weight, args.start_prob, args.descent_weight)
    try:
        model = PPO('MlpPolicy', venv, n_steps=n_steps, batch_size=args.batch, learning_rate=args.lr,
                    seed=args.seed, device='cpu', verbose=1, policy_kwargs=dict(log_std_init=args.log_std_init))
        before = model.policy.parameters_to_vector().copy()
        callbacks = [
            CheckpointCallback(max(1, 20480 // args.n_envs), str(phase_dir / 'checkpoints'), save_vecnormalize=True),
            v8.CurveCallback(eval_env, venv, args.eval_every, args.curve_eval, phase_dir / 'curve.jsonl'),
        ]
        print(f'v10 (v9 + start_prob {args.start_prob}, descent_weight {args.descent_weight}) phase 1: '
              f'{args.steps} steps', flush=True)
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
