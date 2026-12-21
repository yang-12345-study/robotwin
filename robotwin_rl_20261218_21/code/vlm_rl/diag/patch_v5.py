# Build phase1_train_v5.py from phase1_train_v4.py: same PPO setup, descent-stage changes.
from pathlib import Path
s = Path("phase1_train_v4.py").read_text()
def sub(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)

sub('"""Phase-1 (reach pre-grasp, then descend) PPO, v4.\n',
    '"""Phase-1 (reach pre-grasp, then descend) PPO, v5 = v4 PPO + descent-stage changes.\n\n'
    'v4 (seed 0) reached the pre-grasp waypoint in 80-100% of evaluations from 100k steps, but the\n'
    'final grasp gate passed only 0-60% and 0-80% of episodes were terminated for pushing the bottle\n'
    'more than 3 cm. v5 changes only the descent (waypoint 1):\n'
    '  - joint deltas of the arm scaled by DESCENT_ACTION_SCALE (0.04 rad -> 0.016 rad per step)\n'
    '  - continuous bottle-displacement penalty beyond 1 cm (expert peak 1.5 cm, diag/disturb_trace.py)\n'
    '  - continuous horizontal-alignment term while descending\n'
    'Gates (PRE_TOL, GRASP_TOL, HORIZ_TOL, DISTURB_TOL) are unchanged from v3.\n\n'
    'v4 docstring follows.\n')
sub("from phase1_train_v3 import CurriculumEnv, evaluate\n",
    "from phase1_train_v3 import CurriculumEnv, evaluate, GRASP_OFFSET\n\n"
    "DESCENT_ACTION_SCALE = .4\nDISP_FREE = .01\nDISP_WEIGHT = 10.\nHORIZ_WEIGHT = 3.\n\n\n"
    "class DescentEnv(CurriculumEnv):\n"
    "    def step(self, action):\n"
    "        if self.waypoint == 1:\n"
    "            a = np.array(action, np.float32, copy=True)\n"
    "            joints = [slice(0, 6)] if self.arm_only else [slice(0, 6), slice(7, 13)]\n"
    "            for j in joints:  # gripper channels (6, 13) keep full range\n"
    "                a[j] *= DESCENT_ACTION_SCALE\n"
    "            action = a\n"
    "        return super().step(action)\n\n"
    "    def _potential(self, ee, bottle, side):\n"
    "        value = super()._potential(ee, bottle, side)\n"
    "        if self.phase == 1:\n"
    "            displacement = float(np.linalg.norm(bottle[:2] - self.initial_xy))\n"
    "            value -= DISP_WEIGHT * max(displacement - DISP_FREE, 0.)\n"
    "        if self.waypoint == 1:\n"
    "            value -= HORIZ_WEIGHT * float(np.linalg.norm((ee - (bottle + GRASP_OFFSET))[:2]))\n"
    "        return value\n")
sub("    return CurriculumEnv(1, horizon, arm_only)\n", "    return DescentEnv(1, horizon, arm_only)\n")
sub("print(f'v4 phase 1:", "print(f'v5 phase 1:")
Path("phase1_train_v5.py").write_text(s)
print("written")
