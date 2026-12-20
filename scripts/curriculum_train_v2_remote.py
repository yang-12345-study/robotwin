import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from robotwin_env import RoboTwinEnv


class CurriculumEnv(RoboTwinEnv):
    def __init__(self, phase, horizon):
        super().__init__('adjust_bottle')
        self.phase = phase
        self.horizon = horizon
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (24,), np.float32)

    def _state(self):
        engine = self.engine
        side = -1. if engine.qpose_tag == 0 else 1.
        bottle = np.asarray(engine.bottle.get_functional_point(0)[:3])
        get_ee = engine.robot.get_left_ee_pose if side < 0 else engine.robot.get_right_ee_pose
        ee = np.asarray(get_ee()[:3])
        state = np.concatenate([self.q, bottle, ee, [side, .25 * side, self.phase, 1.]])
        return state.astype(np.float32), float(np.linalg.norm(ee - bottle)), bottle, side

    def _potential(self, distance, bottle, side):
        value = -2. * min(distance, 1.)
        if self.phase >= 2:
            value += 6. * np.clip(bottle[2] - self.initial_height, -.1, .18)
        if self.phase == 3 and bottle[2] > self.initial_height + .03:
            value += 4. * np.clip(side * bottle[0], 0., .25)
        return float(value)

    def reset(self, *, seed=None, options=None):
        evaluation = seed is not None and 1_000_000 <= seed < 2_000_000
        if not evaluation:
            gym.Env.reset(self, seed=seed)
        for _ in range(20):
            layout = seed if evaluation else int(self.np_random.integers(2_000_000, 2**31))
            try:
                # The parent uses its seed for both the simulator and its own RNG.
                generator = self.np_random
                try:
                    _, info = super().reset(seed=layout, options=options)
                finally:
                    self._np_random = generator
                break
            except Exception as error:
                if type(error).__name__ != 'UnStableError' or evaluation:
                    raise
                print(f'Unstable training layout: {self.layout}', flush=True)
        else:
            raise RuntimeError('Could not sample a stable training layout in 20 attempts')
        obs, distance, bottle, side = self._state()
        self.initial_height = bottle[2]
        self.potential = self._potential(distance, bottle, side)
        self.lift_streak = 0
        return obs, info

    def step(self, action):
        _, sparse, official_success, timeout, info = super().step(action)
        obs, distance, bottle, side = self._state()
        lifted = bottle[2] > self.initial_height + .05 and distance < .12
        self.lift_streak = self.lift_streak + 1 if lifted else 0
        reached = distance < .055
        stage_success = {1: reached, 2: self.lift_streak >= 3, 3: official_success}[self.phase]
        terminal = bool(stage_success or official_success)
        truncated = bool(not terminal and (timeout or info['step'] >= self.horizon))
        self.done = terminal or truncated
        potential = self._potential(distance, bottle, side)
        reward = potential - self.potential - .002 + float(stage_success) + 2. * sparse
        self.potential = potential
        return obs, reward, terminal, truncated, dict(
            info, stage_success=bool(stage_success), official_success=bool(official_success),
            distance=distance, bottle_height=float(bottle[2]))


def evaluate(model, env, count):
    rows, skipped = [], []
    for seed in range(1_000_000, 1_000_000 + 10 * count):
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
        rows.append(dict(seed=seed, **{key: info[key] for key in (
            'step', 'stage_success', 'official_success', 'distance', 'bottle_height')}))
        if len(rows) == count:
            break
    if len(rows) != count:
        raise RuntimeError(f'Only {len(rows)} stable evaluation layouts of {count}; skipped {skipped}')
    return dict(
        stage_success_rate=float(np.mean([row['stage_success'] for row in rows])),
        official_success_rate=float(np.mean([row['official_success'] for row in rows])),
        evaluations=rows, unstable_seeds=skipped)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--steps', nargs=3, type=int, default=[10000, 20000, 70000])
    parser.add_argument('--rollout', type=int, default=128)
    parser.add_argument('--horizon', type=int, default=160)
    parser.add_argument('--eval', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.rollout < 32 or args.rollout % 32 or min(args.steps) < 1 or min(args.eval, args.horizon) < 1:
        parser.error('Require positive steps, eval and horizon, and rollout divisible by 32')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(vars(args), default=str, indent=2))
    previous_policy = None
    summaries = []
    for phase, steps in enumerate(args.steps, start=1):
        phase_dir = out / f'phase{phase}'
        phase_dir.mkdir()
        env = CurriculumEnv(phase, args.horizon)
        try:
            model = PPO('MlpPolicy', env, n_steps=args.rollout, batch_size=32,
                        learning_rate=3e-4, seed=args.seed + phase - 1, device='cpu', verbose=1)
            if previous_policy:
                source = PPO.load(previous_policy, device='cpu')
                model.policy.load_state_dict(source.policy.state_dict())
            before = model.policy.parameters_to_vector().copy()
            checkpoint_interval = max(args.rollout, (1024 // args.rollout) * args.rollout)
            callback = CheckpointCallback(checkpoint_interval, str(phase_dir / 'checkpoints'))
            print(f'Phase {phase}, requested training steps {steps}', flush=True)
            start = time.monotonic()
            model.learn(steps, callback=callback)
            elapsed = time.monotonic() - start
            after = model.policy.parameters_to_vector()
            if not np.isfinite(after).all() or np.array_equal(before, after):
                raise RuntimeError('PPO weights are non-finite or unchanged')
            previous_policy = phase_dir / 'policy.zip'
            model.save(previous_policy)
            restored = PPO.load(previous_policy, device='cpu')
            np.testing.assert_array_equal(after, restored.policy.parameters_to_vector())
            result = dict(phase=phase, steps=model.num_timesteps, training_seconds=elapsed,
                          **evaluate(restored, env, args.eval))
            (phase_dir / 'evaluation.json').write_text(json.dumps(result, indent=2))
            summaries.append(result)
            print(json.dumps(result), flush=True)
        finally:
            env.close()
    (out / 'summary.json').write_text(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
