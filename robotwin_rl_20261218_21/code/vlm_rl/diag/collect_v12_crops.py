# Crop-and-zoom variant of collect_v12_frames.py (same policies, layouts and snapshot schedule).
# Head camera rendered as Large_D435 (640x480, same pose and fovy as D435) via a patched load_task_args; no RoboTwin
# file is modified. Per snapshot: full 640x480 head image (<stem>_hr.png) and a crop around the bottle grasp point
# (<stem>_crop.png): window CROP_W x 0.75 CROP_W metres at the depth of fp0 + (0, 0, CROP_UP), resized to 640x480.
# The window depends only on the current bottle grasp point and the camera, never on the gripper (no label leak).
# usage: collect_v12_crops.py <out_root> <episodes> <every> <base_seed> <run_dir> <ckpt_step|final> <name>
import sys, json, pickle, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import cv2
from stable_baselines3 import PPO
import robotwin_env as rte

out, count, every, base = Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
run, tag, name = Path(sys.argv[5]).resolve(), sys.argv[6], sys.argv[7]   # resolve before chdir
assert os.environ.get('RT_VISUAL_ROBOT') == '1' and os.environ.get('RT_FAST_STATE') == '1'
HEAD_TYPE, CROP_W, CROP_UP = 'Large_D435', 0.26, 0.05
os.chdir(rte.ROOT)
sys.path.insert(0, str(rte.ROOT))
import scripts.eval_policy_xpolicylab as epx
_load = epx.load_task_args
def _patched(*a, **k):
    args, extra = _load(*a, **k)
    args['camera']['head_camera_type'] = HEAD_TYPE
    return args, extra
epx.load_task_args = _patched   # native() imports load_task_args from this module at call time
import staged_train_v12 as v12

folder = out / name
folder.mkdir(parents=True, exist_ok=False)
d = run / 'staged'
if tag == 'final':
    model, norm = PPO.load(d / 'policy.zip', device='cpu'), pickle.load(open(d / 'vecnormalize.pkl', 'rb'))
else:
    model = PPO.load(d / 'checkpoints' / f'rl_model_{tag}_steps.zip', device='cpu')
    norm = pickle.load(open(d / 'checkpoints' / f'rl_model_vecnormalize_{tag}_steps.pkl', 'rb'))


def snap(e, arm, stem):
    type(e)._update_render(e)          # fast mode disables the instance hook; render on demand
    cam = e.get_obs()['observation']['head_camera']
    img, K, E = cam['rgb'], np.asarray(cam['intrinsic_cv']), np.asarray(cam['extrinsic_cv'])
    centre = np.asarray(e.bottle.get_functional_point(0)[:3]) + np.array([0, 0, CROP_UP])
    xc = E[:3, :3] @ centre + E[:3, 3]
    u, v = (K @ xc)[:2] / xc[2]
    w = CROP_W * K[0, 0] / xc[2]
    hh = .75 * w
    x0, y0, x1, y1 = int(round(u - w / 2)), int(round(v - hh / 2)), int(round(u + w / 2)), int(round(v + hh / 2))
    pad = max(0, -x0, -y0, x1 - img.shape[1], y1 - img.shape[0])
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    crop = padded[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    crop = cv2.resize(crop, (640, 480), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(folder / f'{stem}_hr.png'), img[:, :, ::-1])
    cv2.imwrite(str(folder / f'{stem}_crop.png'), crop[:, :, ::-1])
    return list(img.shape), [x0, y0, x1, y1]


env = v12.make_env(250)
seed, done, rows = base, 0, []
while done < count:
    try:
        obs, _ = env.reset(seed=seed)
    except Exception as error:
        if type(error).__name__ != 'UnStableError':
            raise
        seed += 1
        continue
    e, arm = env.engine, env._arm()
    start = np.asarray(e.bottle.get_functional_point(0)[:3])
    shapes = snap(e, arm, f'{seed}_000')
    ep_rows = [dict(source=name, run=run.name, ckpt=tag, seed=seed, step=0, arm=arm, stage=0, waypoint=0,
                    distance=None, horizontal=None, rot_deg=None, grip_cmd=1.0, gripper=1.0, contact=False,
                    rise=0.0, bottle_xy_disp=0.0, failure=None, event='reset', stem=f'{seed}_000', crop_box=shapes[1])]
    stage, term, trunc = 0, False, False
    while not (term or trunc):
        a, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        obs, _, term, trunc, info = env.step(a)
        step = int(info['step'])
        changed = info['stage'] != stage
        if step % every == 0 or changed or term or trunc:
            stem = f'{seed}_{step:03d}'
            box = snap(e, arm, stem)[1]
            fp0 = np.asarray(e.bottle.get_functional_point(0)[:3])
            ep_rows.append(dict(source=name, run=run.name, ckpt=tag, seed=seed, step=step, arm=arm,
                                stage=int(info['stage']), waypoint=int(info['waypoint']),
                                distance=float(info['distance']), horizontal=float(info['horizontal']),
                                rot_deg=float(info['rot_deg']), grip_cmd=float(info['grip_cmd']),
                                gripper=float(info['gripper']), contact=bool(info['contact']), rise=float(info['rise']),
                                bottle_xy_disp=float(np.linalg.norm(fp0[:2] - start[:2])), failure=info['failure'],
                                event='stage_change' if changed else ('end' if term or trunc else 'periodic'),
                                stem=stem, crop_box=box))
        stage = info['stage']
    for r in ep_rows:
        r.update(episode_success=bool(info['official_success']), episode_failure=info['failure'],
                 episode_max_stage=int(info['max_stage']), episode_steps=int(info['step']),
                 head_shape=shapes[0])
    rows += ep_rows
    print(f"EP {name} seed {seed} {arm} success {info['official_success']} max_stage {info['max_stage']} "
          f"steps {info['step']} frames {len(ep_rows)}", flush=True)
    done += 1
    seed += 1
env.close()
(folder / 'labels.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
print(f'COLLECTED {name} episodes={done} frames={len(rows)}', flush=True)
