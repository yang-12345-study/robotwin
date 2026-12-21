# Build phase1_train_v3.py from phase1_train_v2.py: two waypoints (pre-grasp, then vertical descent),
# bottle-disturbance termination in phase 1, configurable initial policy std.
from pathlib import Path
src = Path("phase1_train_v2.py").read_text()
start = src.index("# Official expert grasps top-down")
end = src.index("def evaluate(")
NEW_ENV = '''# Official expert (diag/replay_reach.py): hovers 0.22 m above functional point 0 (pre-grasp,
# pre_grasp_dis=0.1), descends vertically to 0.12 m above it, then closes the gripper.
PRE_OFFSET = np.array([0., 0., .22])
GRASP_OFFSET = np.array([0., 0., .12])
PRE_TOL = .03          # waypoint 0 -> 1 switch
GRASP_TOL = .02        # phase-1 success: distance to grasp pose
HORIZ_TOL = .01        # phase-1 success: horizontal alignment at grasp pose
DESCENT_HORIZ = .02    # free horizontal slack while descending; penalised beyond this
DISTURB_TOL = .01      # phase 1: bottle pushed more than 1 cm in xy -> terminate with penalty
HOLD_TOL = .04
FULL_SPACE = gym.spaces.Box(-1., 1., (14,), np.float32)


def reach_distance(ee, bottle):
    return float(np.linalg.norm(ee - (bottle + GRASP_OFFSET)))


class CurriculumEnv(RoboTwinEnv):
    def __init__(self, phase, horizon, arm_only=False):
        super().__init__('adjust_bottle')
        self.phase = phase
        self.horizon = horizon
        self.arm_only = arm_only
        self.waypoint = 0
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (28,), np.float32)
        if arm_only:
            self.action_space = gym.spaces.Box(-1., 1., (7,), np.float32)

    def _target(self, bottle):
        return bottle + (PRE_OFFSET if self.waypoint == 0 else GRASP_OFFSET)

    def _state(self):
        engine = self.engine
        side = -1. if engine.qpose_tag == 0 else 1.
        bottle = np.asarray(engine.bottle.get_functional_point(0)[:3])
        get_ee = engine.robot.get_left_ee_pose if side < 0 else engine.robot.get_right_ee_pose
        ee = np.asarray(get_ee()[:3])
        state = np.concatenate([self.q, bottle, ee, self._target(bottle) - ee,
                                [self.waypoint, side, .25 * side, self.phase, 1.]])
        return state.astype(np.float32), ee, bottle, side

    def _potential(self, ee, bottle, side):
        error = ee - self._target(bottle)
        value = -2. * min(float(np.linalg.norm(error)), 1.)
        if self.waypoint == 1:
            value -= 4. * max(float(np.linalg.norm(error[:2])) - DESCENT_HORIZ, 0.)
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
        self.waypoint = 0
        obs, ee, bottle, side = self._state()
        self.initial_height = bottle[2]
        self.initial_xy = bottle[:2].copy()
        self.potential = self._potential(ee, bottle, side)
        self.lift_streak = 0
        return obs, info

    def step(self, action):
        if self.arm_only:
            # Drive only the arm assigned by the task; the other arm holds still (zero delta).
            full = np.zeros(14, np.float32)
            offset = 0 if self.engine.qpose_tag == 0 else 7
            full[offset:offset + 7] = np.clip(np.asarray(action, np.float32), -1., 1.)
            action = full
        # The parent validates against the full 14-D joint-delta space.
        space, self.action_space = self.action_space, FULL_SPACE
        try:
            _, sparse, official_success, timeout, info = super().step(action)
        finally:
            self.action_space = space
        _, ee, bottle, side = self._state()
        switched = self.waypoint == 0 and np.linalg.norm(ee - (bottle + PRE_OFFSET)) < PRE_TOL
        if switched:
            self.waypoint = 1
        obs = self._state()[0]
        distance = reach_distance(ee, bottle)
        horizontal = float(np.linalg.norm((ee - (bottle + GRASP_OFFSET))[:2]))
        disturbed = self.phase == 1 and np.linalg.norm(bottle[:2] - self.initial_xy) > DISTURB_TOL
        lifted = bottle[2] > self.initial_height + .05 and distance < HOLD_TOL
        self.lift_streak = self.lift_streak + 1 if lifted else 0
        reached = self.waypoint == 1 and distance < GRASP_TOL and horizontal < HORIZ_TOL
        stage_success = {1: reached, 2: self.lift_streak >= 3, 3: official_success}[self.phase]
        terminal = bool(stage_success or official_success or disturbed)
        truncated = bool(not terminal and (timeout or info['step'] >= self.horizon))
        self.done = terminal or truncated
        potential = self._potential(ee, bottle, side)
        # On the waypoint switch the shaping baseline restarts at the new target (no jump).
        shaped = .5 if switched else potential - self.potential
        reward = shaped - .002 + float(stage_success) + 2. * sparse - float(disturbed)
        self.potential = potential
        return obs, reward, terminal, truncated, dict(
            info, stage_success=bool(stage_success), official_success=bool(official_success),
            distance=distance, bottle_height=float(bottle[2]), waypoint=self.waypoint,
            horizontal=horizontal, disturbed=bool(disturbed))


'''
s = src[:start] + NEW_ENV + src[end:]
def sub(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
sub("    parser.add_argument('--arm-only', action='store_true')\n",
    "    parser.add_argument('--arm-only', action='store_true')\n"
    "    parser.add_argument('--log-std-init', type=float, default=-1.2)  # std ~0.30\n"
    "    parser.add_argument('--use-sde', action='store_true')\n")
sub("learning_rate=3e-4, seed=args.seed + phase - 1, device='cpu', verbose=1)",
    "learning_rate=3e-4, seed=args.seed + phase - 1, device='cpu', verbose=1,\n"
    "                        use_sde=args.use_sde, policy_kwargs=dict(log_std_init=args.log_std_init))")
# record waypoint / disturbance in evaluation rows
sub("'step', 'stage_success', 'official_success', 'distance', 'bottle_height')}))",
    "'step', 'stage_success', 'official_success', 'distance', 'bottle_height',\n"
    "            'waypoint', 'disturbed')}))")
Path("phase1_train_v3.py").write_text(s)
print("written")
