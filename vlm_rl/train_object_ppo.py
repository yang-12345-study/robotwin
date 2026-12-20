import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from robotwin_env import RoboTwinEnv


class ObjectStateEnv(RoboTwinEnv):
    def __init__(self, task):
        super().__init__(task)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (34,), np.float32)

    def state(self):
        engine = self.engine
        if self.task == 'stack_blocks_two':
            source, target = engine.block2.get_pose(), engine.block1.get_pose()
        else:
            source = engine.box.get_functional_point(0, 'pose')
            target = engine.target_box.get_functional_point(1, 'pose')
        return np.concatenate([
            self.q, source.p, source.q, target.p, target.q,
            engine.robot.get_left_ee_pose()[:3], engine.robot.get_right_ee_pose()[:3]
        ]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        evaluation = seed is not None and 1_000_000 <= seed < 2_000_000
        if not evaluation:
            gym.Env.reset(self, seed=seed)
        generator = self.np_random
        for _ in range(20):
            layout = seed if evaluation else int(generator.integers(2_000_000, 2**31))
            try:
                _, info = super().reset(seed=layout, options=options)
                return self.state(), info
            except Exception as error:
                if type(error).__name__ != 'UnStableError' or evaluation:
                    raise
                print(f'Unstable training layout {layout}', flush=True)
            finally:
                self._np_random = generator
        raise RuntimeError('No stable training layout in 20 attempts')

    def step(self, action):
        _, reward, terminated, truncated, info = super().step(action)
        return self.state(), reward, terminated, truncated, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=['stack_blocks_two', 'handover_block'])
    parser.add_argument('out', type=Path)
    parser.add_argument('--steps', type=int, default=99968)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.steps < 128 or args.steps % 128:
        parser.error('--steps must be a positive multiple of 128')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = ObjectStateEnv(args.task)
    try:
        model = PPO('MlpPolicy', env, n_steps=128, batch_size=32,
                    seed=args.seed, device='cpu', verbose=1)
        initial = model.policy.parameters_to_vector().copy()
        model.learn(args.steps, callback=CheckpointCallback(1024, str(out / 'checkpoints')))
        final = model.policy.parameters_to_vector()
        if not np.isfinite(final).all() or np.array_equal(initial, final):
            raise RuntimeError('Invalid or unchanged PPO weights')
        model.save(out / 'policy')
        restored = PPO.load(out / 'policy', device='cpu')
        np.testing.assert_array_equal(final, restored.policy.parameters_to_vector())
        rows, skipped = [], []
        for layout in range(1_000_001, 1_000_101):
            try:
                obs, _ = env.reset(seed=layout)
            except Exception as error:
                if type(error).__name__ != 'UnStableError':
                    raise
                skipped.append(layout)
                continue
            while True:
                action, _ = restored.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    rows.append(dict(seed=layout, success=bool(info['is_success']), steps=info['step']))
                    break
            if len(rows) == 10:
                break
        summary = dict(task=args.task, steps=model.num_timesteps, episodes=rows, unstable_seeds=skipped,
                       success_rate=float(np.mean([row['success'] for row in rows])) if rows else None)
        (out / 'evaluation.json').write_text(json.dumps(summary, indent=2))
        print(summary, flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
