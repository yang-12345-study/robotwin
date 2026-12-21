# Check v6 canonicalisation: the same canonical action sequence, applied from the home pose in a
# left-side and a right-side layout, should move the active ee by x-mirrored displacements, and the
# canonical observations of the two episodes should match in the arm/ee channels.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import phase1_train_v6 as v6

def find_layout(env, side, start):
    seed = start
    while True:
        try:
            obs, _ = env.reset(seed=seed)
        except Exception as error:
            if type(error).__name__ != 'UnStableError':
                raise
            seed += 1
            continue
        if env.engine.qpose_tag == side:
            return obs, seed
        seed += 1

rng = np.random.default_rng(0)
actions = rng.uniform(-1, 1, (12, 7)).astype(np.float32)
actions[:, 6] = 0.
for base in ('v4', 'v5'):
    env = v6.make_env(160, True, base)
    res = {}
    for side in (0, 1):
        obs0, seed = find_layout(env, side, 1_000_000)
        get_ee = env.engine.robot.get_left_ee_pose if side == 0 else env.engine.robot.get_right_ee_pose
        ee0 = np.asarray(get_ee()[:3])
        for a in actions:
            obs, *_ = env.step(a)
        ee1 = np.asarray(get_ee()[:3])
        res[side] = dict(seed=seed, obs0=obs0, obs=obs, d=ee1 - ee0)
    dl, dr = res[0]['d'], res[1]['d']
    mirrored = np.array([-dl[0], dl[1], dl[2]])
    print(f'V6CHECK base={base} seeds L{res[0]["seed"]} R{res[1]["seed"]} '
          f'disp_left={np.round(dl, 4).tolist()} disp_right={np.round(dr, 4).tolist()} '
          f'mirror_err={np.linalg.norm(mirrored - dr):.4f} disp_norm={np.linalg.norm(dl):.4f}')
    # canonical arm channels after identical canonical actions from home should agree
    qa = res[0]['obs'][:14] - res[0]['obs0'][:14]; qb = res[1]['obs'][:14] - res[1]['obs0'][:14]
    print(f'V6CHECK base={base} canonical_q_delta_maxdiff={np.max(np.abs(qa - qb)):.5f} '
          f'canonical_side_feats L{res[0]["obs"][24:26].tolist()} R{res[1]["obs"][24:26].tolist()} '
          f'canonical_home_ee_x L{res[0]["obs0"][17]:.4f} R{res[1]["obs0"][17]:.4f}')
    env.close()
