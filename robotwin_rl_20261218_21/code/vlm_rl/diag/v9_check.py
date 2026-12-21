# Checks for phase1_train_v9 (ee-delta actions) before training.
# A (scripted controller from the CANONICAL observation): a = clip((target - ee) / POS_STEP) for translation and
#   clip(rot_err / ROT_STEP) for rotation, gripper open. Exercises the mirror maps of both observation and
#   action on right-side layouts. Must pass the v8 waypoint switch and success gate within the horizon, and
#   the shared close-and-lift tail must then lift the bottle.
# B (mirror): identical canonical actions on a left and a right layout give the same canonical ee
#   translation (x reflected) and rotation change ((x, -y, -z)).
# usage: v9_check.py <count> <base_seed>
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import transforms3d as t3d
import phase1_train_v9 as v9
from grasp_check import ee_pose, tail

count, base = int(sys.argv[1]), int(sys.argv[2])
env = v9.make_env(160)
seed, done, passed, lifted, steps = base, 0, 0, 0, []
while done < count:
    try:
        obs, _ = env.reset(seed=seed)
    except Exception as error:
        if type(error).__name__ != 'UnStableError':
            raise
        seed += 1
        continue
    term = trunc = False
    while not (term or trunc):
        a = np.zeros(7, np.float32)
        a[:3] = np.clip(obs[20:23] / v9.POS_STEP, -1, 1)
        a[3:6] = np.clip(obs[28:31] / v9.ROT_STEP, -1, 1)
        a[6] = 1.
        obs, r, term, trunc, info = env.step(a)
    ok = bool(info['stage_success'])
    row = f'CTRL seed {seed} {env._arm()} success {ok} step {info["step"]} dist {info["distance"]:.3f} horiz {info["horizontal"]:.3f} rot {info["rot_deg"]:.1f} ik_fails {info["ik_fails"]} disturbed {info["disturbed"]}'
    if ok:
        t = tail(env.engine, env._arm(), env.initial_height)
        lifted += t['lifted']
        row += f' | lifted {t["lifted"]} dz {t["lift_dz"]:.3f}'
        steps.append(info['step'])
    passed += ok
    print(row, flush=True)
    done += 1
    seed += 1
print(f'CTRL_SUMMARY gate {passed}/{count} lifted {lifted}/{count} steps {steps}', flush=True)

rng = np.random.default_rng(0)
acts = rng.uniform(-1, 1, (12, 7)).astype(np.float32)
acts[:, 6] = 0.
res = {}
for side in (0, 1):
    s = base
    while True:
        try:
            env.reset(seed=s)
        except Exception as error:
            if type(error).__name__ != 'UnStableError':
                raise
            s += 1
            continue
        if env.engine.qpose_tag == side:
            break
        s += 1
    p0 = ee_pose(env.engine, env._arm())
    for a in acts:
        env.step(a)
    p1 = ee_pose(env.engine, env._arm())
    d = p1[:3] - p0[:3]
    axis, ang = t3d.axangles.mat2axangle(t3d.quaternions.quat2mat(p1[3:]) @ t3d.quaternions.quat2mat(p0[3:]).T)
    w = np.asarray(axis) * ang
    if side == 1:
        d, w = np.array([-d[0], d[1], d[2]]), np.array([w[0], -w[1], -w[2]])
    res[side] = (s, d, w)
(sl, dl, wl), (sr, dr, wr) = res[0], res[1]
print(f'MIRROR9 seeds L{sl} R{sr} disp L {np.round(dl, 4).tolist()} R {np.round(dr, 4).tolist()} max_diff {np.max(np.abs(dl - dr)):.4f} '
      f'| rot L {np.round(wl, 4).tolist()} R {np.round(wr, 4).tolist()} max_diff {np.max(np.abs(wl - wr)):.4f}', flush=True)
env.close()
