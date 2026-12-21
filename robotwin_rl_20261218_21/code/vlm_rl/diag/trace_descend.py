# Trace the truth-mode descend hint on the s2 policy: d, h, bottle xy displacement, z of ee, per step.
import sys, pickle
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import numpy as np
from stable_baselines3 import PPO
import staged_hint_v13 as v13
layout, steps = int(sys.argv[1]), int(sys.argv[2])
cfg = dict(descend_steps=steps)
d = HERE / 'runs' / 'staged_v12_s2_fast_20261221' / 'staged'
model, norm = PPO.load(d / 'policy.zip', device='cpu'), pickle.load(open(d / 'vecnormalize.pkl', 'rb'))
env = v13.make_env(250, mode='truth', **cfg)
obs, _ = env.reset(seed=layout)
term = trunc = False
while not (term or trunc):
    a, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
    obs, r, term, trunc, info = env.step(a)
    if info['hint_calls'] or info['step'] >= 45:
        b = np.asarray(env.engine.bottle.get_functional_point(0)[:3])
        disp = np.linalg.norm(b[:2] - env.initial_xy)
        ee = env._ee_pose()[:3]
        print(f"T {info['step']} hint {info.get('hint', '-'):7s} stage {info['stage']} d {info['distance']:.3f} h {info['horizontal']:.3f} "
              f"ee_z {ee[2]:.3f} fp0_z {b[2]:.3f} disp {disp:.3f} contact {info['contact']} cmd {info['grip_cmd']:.2f} "
              f"a {np.round(a, 2).tolist()} fail {info['failure']}", flush=True)
    if info['step'] > 140:
        break
env.close()
