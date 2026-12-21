from pathlib import Path
p = Path("robotwin_env.py"); s = p.read_text()
def sub(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
sub("import gymnasium as gym\n",
    "import gymnasium as gym\n\n"
    "# Opt-in fast mode for state-only policies: skip camera rendering and renderer pose sync.\n"
    "# Physics and the 14-D joint vector are unchanged (verified by diag/fast_equiv.py).\n"
    "FAST_STATE = os.environ.get('RT_FAST_STATE') == '1'\n")
sub("    return env\n\n\ndef read(env):\n",
    "    if FAST_STATE:\n"
    "        env._update_render = lambda: None\n"
    "    return env\n\n\n"
    "def read_state(env):\n"
    "    # Same vector get_obs() builds for joint_action, without rendering.\n"
    "    q = np.array(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState(), dtype=np.float32)\n"
    "    if q.shape != (14,) or not np.isfinite(q).all():\n"
    "        raise ValueError('Expected ALOHA 14-D joint vector')\n"
    "    return q, None\n\n\n"
    "def read(env):\n"
    "    if FAST_STATE:\n"
    "        return read_state(env)\n")
p.write_text(s); print("patched")
