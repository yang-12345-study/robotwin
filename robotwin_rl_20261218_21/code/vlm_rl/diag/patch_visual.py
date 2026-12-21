from pathlib import Path
p = Path("robotwin_env.py"); s = p.read_text()
def sub(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
sub("FAST_STATE = os.environ.get('RT_FAST_STATE') == '1'\n",
    "FAST_STATE = os.environ.get('RT_FAST_STATE') == '1'\n"
    "# Opt-in visible robot for image collection: the node lacks the textured robot meshes and the default\n"
    "# embodiment has no <visual> elements; aloha-agilex-stlvisual reuses the collision STLs as grey visuals.\n"
    "VISUAL_ROBOT = os.environ.get('RT_VISUAL_ROBOT') == '1'\n")
sub("    args.update(eval_mode=True,",
    "    if VISUAL_ROBOT:\n"
    "        visual = str(ROOT / 'assets/embodiments/aloha-agilex-stlvisual')\n"
    "        args.update(left_robot_file=visual, right_robot_file=visual)\n"
    "    args.update(eval_mode=True,")
p.write_text(s); print("patched")
