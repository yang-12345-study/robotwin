import os, sys, contextlib, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, cv2
import robotwin_env as rw
from replay_test import pre, chunk
tag = "vis" if rw.VISUAL_ROBOT else "novis"
e = rw.native("adjust_bottle", 0)
qs, fps, ees = [], [], []
outdir = Path(__file__).with_name("visual_frames"); outdir.mkdir(exist_ok=True)
for i, q in enumerate(np.concatenate([pre, chunk])):
    with contextlib.redirect_stdout(io.StringIO()):
        e.take_action(q.copy(), action_type="qpos")
    qs.append(rw.read_state(e)[0]); fps.append(e.bottle.get_functional_point(0)[:3]); ees.append(e.robot.get_left_ee_pose()[:3])
    if i in (0, 48, 85):
        type(e)._update_render(e); o = e.get_obs()["observation"]
        cv2.imwrite(str(outdir / f"{tag}_{i}_head.png"), o["head_camera"]["rgb"][:, :, ::-1])
        cv2.imwrite(str(outdir / f"{tag}_{i}_wrist.png"), o["left_camera"]["rgb"][:, :, ::-1])
    if e.eval_success: break
np.savez(outdir / f"{tag}.npz", q=np.array(qs), fp=np.array(fps), ee=np.array(ees), success=e.eval_success)
print("VISEQ", tag, "steps", len(qs), "success", e.eval_success)
other = outdir / ("novis.npz" if tag == "vis" else "vis.npz")
if other.exists():
    ref = np.load(other)
    for k in ("q", "fp", "ee"):
        print("VISEQ compare", k, ref[k].shape, np.array(qs if k=="q" else fps if k=="fp" else ees).shape, "identical", np.array_equal(ref[k], np.array(qs if k=="q" else fps if k=="fp" else ees)))
