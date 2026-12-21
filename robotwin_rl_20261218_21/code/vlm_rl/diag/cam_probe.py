import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import robotwin_env as rte
os.chdir(rte.ROOT); sys.path.insert(0, str(rte.ROOT))
import scripts.eval_policy_xpolicylab as epx
_orig = epx.load_task_args
def patched(*a, **k):
    args, x = _orig(*a, **k)
    args['camera']['head_camera_type'] = os.environ.get('RT_HEAD_CAMERA', 'D435')
    return args, x
epx.load_task_args = patched
import staged_train_v12 as v12
env = v12.make_env(250)
obs, _ = env.reset(seed=1800000)
e = env.engine
type(e)._update_render(e)
o = e.get_obs()['observation']
h = o['head_camera']
print('KEYS', list(h.keys()), h['rgb'].shape)
print('K', np.round(h['intrinsic_cv'], 2).tolist()); print('E', np.round(h['extrinsic_cv'], 3).tolist())
print('bottle pose', e.bottle.get_pose().p, 'fp0', e.bottle.get_functional_point(0)[:3])
print('random_head_camera_dis', getattr(e, 'random_head_camera_dis', None))
env.close()
