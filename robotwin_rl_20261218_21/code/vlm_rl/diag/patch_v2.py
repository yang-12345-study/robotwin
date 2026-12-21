from pathlib import Path
p = Path("phase1_train_v2.py"); s = p.read_text()
def sub(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
# 1) reach target = pre-grasp point 0.12 m above fp0 (measured from the official expert replay)
sub("from robotwin_env import RoboTwinEnv\n",
    "from robotwin_env import RoboTwinEnv\n\n"
    "# Official expert grasps top-down with ee 0.12 m above functional point 0 (diag/replay_reach.py:\n"
    "# min ee-fp0 distance 0.117 m). The v1 gate (ee-fp0 < 0.055) was unreachable.\n"
    "GRASP_OFFSET = np.array([0., 0., .12])\nREACH_TOL = .03\nHOLD_TOL = .04\n\n"
    "def reach_distance(ee, bottle):\n    return float(np.linalg.norm(ee - (bottle + GRASP_OFFSET)))\n")
sub("    def __init__(self, phase, horizon):\n        super().__init__('adjust_bottle')\n        self.phase = phase\n        self.horizon = horizon\n        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (24,), np.float32)\n",
    "    def __init__(self, phase, horizon, arm_only=False):\n        super().__init__('adjust_bottle')\n        self.phase = phase\n        self.horizon = horizon\n        self.arm_only = arm_only\n        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (27,), np.float32)\n        if arm_only:\n            self.action_space = gym.spaces.Box(-1., 1., (7,), np.float32)\n")
sub("        state = np.concatenate([self.q, bottle, ee, [side, .25 * side, self.phase, 1.]])\n        return state.astype(np.float32), float(np.linalg.norm(ee - bottle)), bottle, side\n",
    "        target = bottle + GRASP_OFFSET\n        state = np.concatenate([self.q, bottle, ee, target - ee, [side, .25 * side, self.phase, 1.]])\n        return state.astype(np.float32), reach_distance(ee, bottle), bottle, side\n")
sub("    def step(self, action):\n        _, sparse, official_success, timeout, info = super().step(action)\n",
    "    def step(self, action):\n        if self.arm_only:\n            # Drive only the arm assigned by the task; the other arm holds still (zero delta).\n            full = np.zeros(14, np.float32)\n            offset = 0 if self.engine.qpose_tag == 0 else 7\n            full[offset:offset + 7] = np.clip(np.asarray(action, np.float32), -1., 1.)\n            action = full\n        _, sparse, official_success, timeout, info = super().step(action)\n")
sub("        lifted = bottle[2] > self.initial_height + .05 and distance < .12\n", "        lifted = bottle[2] > self.initial_height + .05 and distance < HOLD_TOL\n")
sub("        reached = distance < .055\n", "        reached = distance < REACH_TOL\n")
# 2) CLI flags + periodic evaluation curve
sub("    parser.add_argument('--seed', type=int, default=0)\n",
    "    parser.add_argument('--seed', type=int, default=0)\n    parser.add_argument('--arm-only', action='store_true')\n    parser.add_argument('--eval-every', type=int, default=20000)\n    parser.add_argument('--curve-eval', type=int, default=5)\n")
sub("        env = CurriculumEnv(phase, args.horizon)\n", "        env = CurriculumEnv(phase, args.horizon, args.arm_only)\n        eval_env = CurriculumEnv(phase, args.horizon, args.arm_only)\n")
sub("            callback = CheckpointCallback(checkpoint_interval, str(phase_dir / 'checkpoints'))\n",
    "            curve = CurveCallback(eval_env, args.eval_every, args.curve_eval, phase_dir / 'curve.jsonl')\n            callback = [CheckpointCallback(checkpoint_interval, str(phase_dir / 'checkpoints')), curve]\n")
sub("        finally:\n            env.close()\n", "        finally:\n            env.close()\n            eval_env.close()\n")
sub("def main():\n",
    "class CurveCallback(BaseCallback):\n"
    "    def __init__(self, env, every, count, path):\n        super().__init__()\n        self.env, self.every, self.count, self.path, self.next = env, every, count, path, every\n"
    "    def _on_step(self):\n        if self.num_timesteps >= self.next:\n            self.next += self.every\n"
    "            r = evaluate(self.model, self.env, self.count, base=1_500_000)\n"
    "            row = dict(step=self.num_timesteps, stage_success_rate=r['stage_success_rate'],\n"
    "                       mean_final_distance=float(np.mean([e['distance'] for e in r['evaluations']])))\n"
    "            with open(self.path, 'a') as f:\n                f.write(json.dumps(row) + '\\n')\n            print('CURVE', json.dumps(row), flush=True)\n        return True\n\n\ndef main():\n")
sub("from stable_baselines3.common.callbacks import CheckpointCallback\n", "from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback\n")
# curve evaluation uses a disjoint seed block (1.5M+) so the final 1.0M+ test layouts stay held out
sub("def evaluate(model, env, count):\n    rows, skipped = [], []\n    for seed in range(1_000_000, 1_000_000 + 10 * count):\n",
    "def evaluate(model, env, count, base=1_000_000):\n    rows, skipped = [], []\n    for seed in range(base, base + 10 * count):\n")
p.write_text(s); print("patched")
