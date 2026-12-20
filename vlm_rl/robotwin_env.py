from pathlib import Path
import os, sys
import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'RoboTwin'
TASKS = {
    'adjust_bottle': 'Lift the bottle outward on its starting side, above the table.',
    'stack_blocks_two': 'Stack the second block on the first and open both grippers.',
    'handover_block': 'Pass the block between arms and place it on the target with the right gripper open.',
}


def native(task, seed):
    if task not in TASKS:
        raise ValueError(task)
    # RoboTwin resolves its model paths from the repository root.
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.eval_policy_xpolicylab import class_decorator, load_task_args
    args, _ = load_task_args(dict(task_name=task, task_config='demo_clean', policy_name='ppo'))
    args.update(eval_mode=True, render_freq=0, save_data=False, need_plan=True,
                eval_video_log=False, eval_video_save_dir=None)
    env = class_decorator(task)
    # setup_demo resets global RNGs. Keep the learner's sampling stream independent.
    import torch, random
    state, py_state = np.random.get_state(), random.getstate()
    try:
        with torch.random.fork_rng():
            random.seed(int(seed))
            env.setup_demo(now_ep_num=0, seed=int(seed), is_test=True, **args)
    finally:
        np.random.set_state(state)
        random.setstate(py_state)
    return env


def read(env):
    o = env.get_obs()
    q = np.array(o['joint_action']['vector'], dtype=np.float32)
    rgb = np.array(o['observation']['head_camera']['rgb'], copy=True)
    if q.shape != (14,) or not np.isfinite(q).all() or rgb.dtype != np.uint8 or rgb.shape[2:] != (3,):
        raise ValueError('Expected ALOHA 14-D joint vector and uint8 RGB')
    return q, rgb


class RoboTwinEnv(gym.Env):
    def __init__(self, task, factory=native):
        self.task, self.factory, self.engine = task, factory, None
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (14,), np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (14,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        self.layout = int(seed if seed is not None else self.np_random.integers(2**31))
        self.engine = self.factory(self.task, self.layout)
        self.q, self.rgb = read(self.engine)
        self.done = False
        return self.q.copy(), {'layout': self.layout}

    def step(self, action):
        if self.engine is None or self.done:
            raise gym.error.ResetNeeded('reset required')
        a = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(a):
            raise ValueError('invalid normalized joint delta')
        target = self.q + a * np.float32(.04)
        target[[6,13]] = np.clip(self.q[[6,13]] + .1*a[[6,13]], 0, 1)
        e = self.engine
        e.take_action(target, action_type='qpos')
        self.q, self.rgb = read(e)
        success = bool(e.eval_success)
        timeout = not success and bool(e.take_action_cnt >= e.step_lim)
        self.done = success or timeout
        return self.q.copy(), float(success), success, timeout, dict(
            is_success=success, layout=self.layout, target=target, step=e.take_action_cnt)

    def close(self):
        if self.engine is not None:
            self.engine.close_env()
            self.engine = None
