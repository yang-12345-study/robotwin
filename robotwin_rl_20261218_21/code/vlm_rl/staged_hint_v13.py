"""Staged v12 + bottleneck hints (v13). Same env, reward, observation, PPO settings and evaluation as
staged_train_v12.py; the only change is an optional hint during TRAINING rollouts (evaluation never hints).

Trigger (identical in every hint group): gripper command >= 0.8, stage <= 1, end effector within 3 cm horizontally
and 15 cm of the grasp pose, and the end effector moved < STALL_MOVE over the last STALL_STEPS steps ("stalled
near the bottle with the gripper open"). At most BUDGET hints per episode, COOLDOWN steps between hints.
Decision (the only difference between groups):
  vlm     Qwen3-VL few-shot "is the open gripper still hovering above the bottle?" on the head-camera crop
          (vlm_hint.py; offline accuracy 0.91 on the v12 bottleneck frames)  p >= 0.5 -> descend, else close
  truth   simulator: distance to the grasp pose >= 2 cm -> descend, else close (a perfect judge)
  random  descend or close with probability 1/2
  none    no hints (= v12)
Hint macro (overrides the policy action, in the policy's canonical mirrored action space):
  descend DESCEND_STEPS x v10.scripted_action(obs) = proportional move toward the expert grasp pose (position and
          orientation, <= 1 cm / 0.05 rad per step, no overshoot), gripper kept open. (A first version moved straight
          down 1 cm per step; from the v12 seed-2 hover pose the fingers touched the bottle 6 cm above the grasp pose
          and the policy then pushed it away - diag/trace_descend.py.)
  close   CLOSE_STEPS x (0, 0, 0, 0, 0, 0, -1)      = gripper command -0.1 per step
The executed hint action is reported in info['hint_action']; HintCallback writes it into the PPO rollout buffer in
place of the sampled action, with its log-probability under the current policy (so PPO credits the action that was
actually executed). Every hint decision is logged to <run>/staged/hints/*.jsonl.
"""
import argparse
import functools
import json
import os
import time
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

import staged_train_v12 as v12
import phase1_train_v8 as v8
import phase1_train_v9 as v9
import phase1_train_v10 as v10
from phase1_train_v6 import NormalizedPolicy

MODES = ('none', 'vlm', 'truth', 'random')
HINT_ACTION = {'close': np.array([0, 0, 0, 0, 0, 0, -1], np.float32)}   # descend is state dependent (scripted)
DEFAULTS = dict(budget=3, stall_steps=10, stall_move=.01, cooldown=10, descend_steps=10, close_steps=8,
                align_tol=.03, near=.15, open_cmd=.8, truth_close=.02)


class HintEnv(v12.StagedEnv):
    def __init__(self, horizon, rot_weight, descent_weight, horiz_weight, horiz_slack, mode='none', log_dir=None,
                 vlm_url=None, hint_seed=0, **cfg):
        assert mode in MODES
        if mode != 'none':
            import vlm_hint
            vlm_hint.ensure_head_camera()      # same Large_D435 head camera in every hint group (physics unchanged)
        super().__init__(horizon, rot_weight, descent_weight, horiz_weight, horiz_slack)
        self.mode, self.cfg = mode, {**DEFAULTS, **cfg}
        self.log_dir, self.vlm_url, self.judge, self.log = log_dir, vlm_url, None, None
        self.rng = np.random.default_rng(hint_seed)
        self._clear()

    def _clear(self):
        self.macro, self.calls, self.next_ok, self.hist, self.last = None, 0, 0, [], None

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._clear()
        return obs, info

    def _stalled(self):
        c, last = self.cfg, self.last
        if last is None or len(self.hist) <= c['stall_steps']:
            return False
        moved = float(np.linalg.norm(self.hist[-1] - self.hist[-1 - c['stall_steps']]))
        return (self.stage <= 1 and self.grip_cmd >= c['open_cmd'] and last['horizontal'] < c['align_tol']
                and last['distance'] < c['near'] and moved < c['stall_move'])

    def _decide(self):
        c = self.cfg
        rec = dict(mode=self.mode, layout=self.layout, step=int(self.engine.take_action_cnt),
                                stage=self.stage, waypoint=self.waypoint, distance=self.last['distance'],
                                horizontal=self.last['horizontal'], grip_cmd=self.grip_cmd, call=self.calls + 1,
                                truth='close' if self.last['distance'] < c['truth_close'] else 'descend', pid=os.getpid())
        if self.mode == 'truth':
            kind = rec['truth']
        elif self.mode == 'random':
            kind = 'descend' if self.rng.random() < .5 else 'close'
        else:
            import vlm_hint
            if self.judge is None:
                self.judge = vlm_hint.DescendJudge(self.vlm_url)
            t = time.monotonic()
            crop = vlm_hint.crop_head(self.engine)
            rec['render_seconds'] = time.monotonic() - t
            p, reason, seconds, raw = self.judge.ask(crop, self._arm())
            rec.update(p=p, reason=reason, seconds=seconds)
            if p is None:                      # invalid answer: no hint this time (counted, logged)
                rec['kind'] = None
                self._write(rec)
                return None
            kind = 'descend' if p >= .5 else 'close'
        rec['kind'] = kind
        self._write(rec)
        return kind

    def _write(self, rec):
        if self.log_dir is None:
            return
        if self.log is None:
            Path(self.log_dir).mkdir(parents=True, exist_ok=True)
            self.log = open(Path(self.log_dir) / f'hints_{os.getpid()}.jsonl', 'a')
        self.log.write(json.dumps(rec) + '\n')
        self.log.flush()

    def step(self, action):
        hint = None
        if self.mode != 'none' and self.engine is not None and not self.done:
            c = self.cfg
            if self.macro is not None:
                hint = self.macro[0]
            elif (self.calls < c['budget'] and int(self.engine.take_action_cnt) >= self.next_ok and self._stalled()):
                kind = self._decide()
                self.calls += 1
                n = c['descend_steps'] if kind == 'descend' else c['close_steps']
                self.next_ok = int(self.engine.take_action_cnt) + (n if kind else 0) + c['cooldown']
                if kind is not None:
                    self.macro, hint = [kind, n], kind
            if hint is not None:
                action = v10.scripted_action(self._state()[0]) if hint == 'descend' else HINT_ACTION[hint].copy()
                self.macro[1] -= 1
                if self.macro[1] <= 0:
                    self.macro = None
        obs, reward, terminal, truncated, info = super().step(action)
        self.hist.append(np.asarray(self._ee_pose()[:3], float))
        self.last = dict(distance=info['distance'], horizontal=info['horizontal'])
        if hint is not None:
            info['hint_action'], info['hint'] = action, hint
        info['hint_calls'] = self.calls
        if terminal or truncated:
            self.macro = None
        return obs, reward, terminal, truncated, info

    def close(self):
        if self.log is not None:
            self.log.close()
            self.log = None
        super().close()


def make_env(horizon, rot_weight=v9.ROT_WEIGHT, descent_weight=10., horiz_weight=10., horiz_slack=0., mode='none',
             log_dir=None, vlm_url=None, hint_seed=0, **cfg):
    return HintEnv(horizon, rot_weight, descent_weight, horiz_weight, horiz_slack, mode, log_dir, vlm_url, hint_seed, **cfg)


class HintCallback(BaseCallback):
    """Write executed hint actions (and their log-probabilities under the current policy) into the rollout buffer.
    collect_rollouts calls on_step after env.step and before rollout_buffer.add, with `actions` (numpy) and
    `log_probs` (torch) in locals; both are modified in place."""
    def __init__(self, path):
        super().__init__()
        self.path, self.replaced, self.by_kind = path, 0, {'descend': 0, 'close': 0}
        self.next_report, self.pending, self.verified = 0, [], 0

    def _on_step(self):
        infos, actions, log_probs = self.locals['infos'], self.locals['actions'], self.locals['log_probs']
        obs_tensor = self.locals['obs_tensor']
        idx = [i for i, info in enumerate(infos) if 'hint_action' in info]
        if idx:
            hint = np.stack([infos[i]['hint_action'] for i in idx]).astype(np.float32)
            with th.no_grad():
                _, lp, _ = self.model.policy.evaluate_actions(obs_tensor[idx], th.as_tensor(hint, device=self.model.device))
            if not th.isfinite(lp).all():
                raise RuntimeError('non-finite hint log-probability')
            pos = self.model.rollout_buffer.pos          # row that rollout_buffer.add is about to write
            for j, i in enumerate(idx):
                actions[i] = hint[j]
                log_probs[i] = lp[j]
                self.by_kind[infos[i]['hint']] += 1
                self.pending.append((pos, i, hint[j].copy(), float(lp[j])))
            self.replaced += len(idx)
        if self.num_timesteps >= self.next_report:
            self.next_report += 20480
            with open(self.path, 'a') as f:
                f.write(json.dumps(dict(step=self.num_timesteps, replaced=self.replaced, verified=self.verified,
                                        **self.by_kind)) + '\n')
        return True

    def _on_rollout_end(self):
        buf = self.model.rollout_buffer                 # check every replacement really reached the buffer
        for pos, i, a, lp in self.pending:
            if not (np.allclose(buf.actions[pos, i], a) and abs(float(buf.log_probs[pos, i]) - lp) < 1e-4):
                raise RuntimeError(f'hint action not in rollout buffer at {pos},{i}')
        self.verified += len(self.pending)
        self.pending = []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--hint', choices=MODES, required=True)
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
    parser.add_argument('--vlm-url', default='http://127.0.0.1:18086/v1')
    for k, v in DEFAULTS.items():
        parser.add_argument('--' + k.replace('_', '-'), type=type(v), default=v)
    args = parser.parse_args()
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    n_steps = args.rollout_total // args.n_envs
    if n_steps * args.n_envs != args.rollout_total or (args.rollout_total % args.batch):
        parser.error('rollout-total must be divisible by n-envs and by batch')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    run_dir = out / 'staged'
    run_dir.mkdir()
    (out / 'config.json').write_text(json.dumps(dict(
        vars(args), ACTION='ee_delta', VERSION='staged_hint_v13', BASE='staged_v12', TASK='full adjust_bottle',
        HINT_CFG=cfg, HINT_ACTION=dict(descend='v10.scripted_action(obs)', close=HINT_ACTION['close'].tolist()), POS_STEP=v9.POS_STEP,
        ROT_STEP=v9.ROT_STEP, GOAL={str(k): v.tolist() for k, v in v12.GOAL.items()}, CLOSE_DONE=v12.CLOSE_DONE,
        MISS_GRIP=v12.MISS_GRIP, LIFT_DONE=v12.LIFT_DONE, HORIZ_TOL=v8.HORIZ_TOL,
        RT_VISUAL_ROBOT=os.environ.get('RT_VISUAL_ROBOT'), RT_FAST_STATE=os.environ.get('RT_FAST_STATE')),
        default=str, indent=2))
    base = (args.horizon, v9.ROT_WEIGHT, 10., 10., 0.)
    # same construction as make_vec_env in v12 (Monitor wrapper, action_space.seed(seed + rank), venv.seed(seed)),
    # with a per-rank hint seed for the random group
    fns = [functools.partial(_ranked, i, args.seed, functools.partial(
        make_env, *base, mode=args.hint, log_dir=str(run_dir / 'hints'), vlm_url=args.vlm_url,
        hint_seed=args.seed * 1000 + i, **cfg)) for i in range(args.n_envs)]
    venv = SubprocVecEnv(fns, start_method='spawn')
    venv.seed(args.seed)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10., gamma=.99)
    eval_env = v12.make_env(*base)                   # evaluation never hints (same as v12)
    try:
        model = PPO('MlpPolicy', venv, n_steps=n_steps, batch_size=args.batch, learning_rate=args.lr,
                    seed=args.seed, device='cpu', verbose=1, policy_kwargs=dict(log_std_init=args.log_std_init))
        before = model.policy.parameters_to_vector().copy()
        callbacks = [
            HintCallback(run_dir / 'hint_counts.jsonl'),
            CheckpointCallback(max(1, 40960 // args.n_envs), str(run_dir / 'checkpoints'), save_vecnormalize=True),
            v12.CurveCallback(eval_env, venv, args.eval_every, args.curve_eval, run_dir / 'curve.jsonl'),
        ]
        print(f'staged hint v13 ({args.hint}): {args.steps} steps', flush=True)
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
        result = dict(steps=model.num_timesteps, training_seconds=elapsed, hints_replaced=callbacks[0].replaced,
                      hints_verified=callbacks[0].verified,
                      hints_by_kind=callbacks[0].by_kind,
                      **v12.evaluate(NormalizedPolicy(restored, venv), eval_env, args.eval))
        (run_dir / 'evaluation.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    finally:
        venv.close()
        eval_env.close()


def _ranked(rank, seed, fn):
    from stable_baselines3.common.monitor import Monitor
    env = fn()
    env.action_space.seed(seed + rank)
    return Monitor(env)


if __name__ == '__main__':
    main()
