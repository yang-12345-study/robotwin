# Build phase1_train_v6.py from phase1_train_v5.py: left/right mirror canonicalisation on top of
# either the v4 environment (phase1_train_v3.CurriculumEnv) or the v5 environment (DescentEnv).
from pathlib import Path
s = Path("phase1_train_v5.py").read_text()
def sub(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)

sub('"""Phase-1 (reach pre-grasp, then descend) PPO, v5 = v4 PPO + descent-stage changes.\n',
    '"""Phase-1 PPO, v6 = v4 PPO + left/right mirror canonicalisation (base env: v4 or v5).\n\n'
    'Per-side evaluation (diag/eval_side.py) showed one policy often learns only one side, because the\n'
    'same 7-D output drives either the left or the right arm. Mirror map measured by kinematics\n'
    '(diag/mirror_signs.py, diag/mirror_orient.py): right_joint = MIRROR * left_joint with\n'
    'MIRROR = (-1, 1, 1, 1, -1, -1) (ee position error <= 2 mm, orientation 0.045 Frobenius), gripper\n'
    'unchanged. Right-side episodes are presented to the policy as left-side episodes: arms swapped and\n'
    'sign-mapped, x coordinates negated, side features fixed to the left value; the canonical action is\n'
    'mapped back with the same signs. Rewards and gates are computed in the world frame, unchanged.\n\n'
    'v5 docstring follows.\n')
sub("from phase1_train_v3 import CurriculumEnv, evaluate, GRASP_OFFSET\n",
    "from phase1_train_v3 import CurriculumEnv, evaluate, GRASP_OFFSET\n\n"
    "MIRROR = np.array([-1., 1., 1., 1., -1., -1.], np.float32)\n\n\n"
    "def mirror_obs(state):\n"
    "    # v3 layout: q14 | bottle 14:17 | ee 17:20 | target-ee 20:23 | waypoint 23 | side 24 | .25 side 25 | phase 26 | 1 27\n"
    "    out = state.copy()\n"
    "    q = state[:14]\n"
    "    out[0:6], out[6] = MIRROR * q[7:13], q[13]\n"
    "    out[7:13], out[13] = MIRROR * q[0:6], q[6]\n"
    "    for x in (14, 17, 20):\n"
    "        out[x] = -state[x]\n"
    "    out[24], out[25] = -1., -.25\n"
    "    return out\n\n\n"
    "class MirrorMixin:\n"
    "    def _state(self):\n"
    "        state, ee, bottle, side = super()._state()\n"
    "        if side > 0:\n"
    "            state = mirror_obs(state)\n"
    "        return state, ee, bottle, side\n\n"
    "    def step(self, action):\n"
    "        if self.engine.qpose_tag == 1:\n"
    "            a = np.array(action, np.float32, copy=True)\n"
    "            a[:6] *= MIRROR\n"
    "            action = a\n"
    "        return super().step(action)\n")
sub("def make_env(horizon, arm_only):\n    return DescentEnv(1, horizon, arm_only)\n",
    "class MirrorV4Env(MirrorMixin, CurriculumEnv):\n    pass\n\n\n"
    "class MirrorV5Env(MirrorMixin, DescentEnv):\n    pass\n\n\n"
    "def make_env(horizon, arm_only, base='v5'):\n"
    "    if not arm_only:\n        raise ValueError('mirror canonicalisation needs --arm-only')\n"
    "    return (MirrorV5Env if base == 'v5' else MirrorV4Env)(1, horizon, arm_only)\n")
sub("    parser.add_argument('--arm-only', action='store_true')\n",
    "    parser.add_argument('--arm-only', action='store_true')\n"
    "    parser.add_argument('--base', choices=['v4', 'v5'], default='v5')\n")
sub("functools.partial(make_env, args.horizon, args.arm_only)", "functools.partial(make_env, args.horizon, args.arm_only, args.base)")
sub("    eval_env = make_env(args.horizon, args.arm_only)\n", "    eval_env = make_env(args.horizon, args.arm_only, args.base)\n")
sub("print(f'v5 phase 1:", "print(f'v6 ({args.base} env, mirrored) phase 1:")
Path("phase1_train_v6.py").write_text(s)
print("written")
