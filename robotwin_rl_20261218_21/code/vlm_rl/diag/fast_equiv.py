# Equivalence + speed check for RT_FAST_STATE. Run twice (RT_FAST_STATE=0 and =1); each run
# replays the official expert (seed 0) and a fixed random joint-delta rollout (seed 1000000),
# then writes per-step q / fp0 / ee traces to diag/fast_equiv_<mode>.npz.
import os, sys, time, contextlib, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import robotwin_env as rw
from replay_test import pre, chunk
mode = '1' if rw.FAST_STATE else '0'
out = {}
t = time.monotonic()
e = rw.native('adjust_bottle', 0)
qs, fps, ees = [], [], []
for q in np.concatenate([pre, chunk]):
    with contextlib.redirect_stdout(io.StringIO()):
        e.take_action(q.copy(), action_type='qpos')
    qs.append(rw.read(e)[0]); fps.append(e.bottle.get_functional_point(0)[:3]); ees.append(e.robot.get_left_ee_pose()[:3])
    if e.eval_success: break
out.update(expert_q=np.array(qs), expert_fp=np.array(fps), expert_ee=np.array(ees), expert_success=e.eval_success)
e.close_env()
t_expert = time.monotonic() - t
env = rw.RoboTwinEnv('adjust_bottle')
obs, _ = env.reset(seed=1_000_000)
rng = np.random.default_rng(0)
qs, fps = [obs], []
t = time.monotonic()
for _ in range(160):
    with contextlib.redirect_stdout(io.StringIO()):
        obs, r, done, trunc, info = env.step(rng.uniform(-1, 1, 14).astype(np.float32))
    qs.append(obs); fps.append(env.engine.bottle.get_functional_point(0)[:3])
    if done or trunc: break
t_random = time.monotonic() - t
out.update(random_q=np.array(qs), random_fp=np.array(fps))
env.close()
np.savez(Path(__file__).with_name(f'fast_equiv_{mode}.npz'), **out)
print(f'FASTEQ mode={mode} expert_steps={len(out["expert_q"])} expert_success={out["expert_success"]} '
      f'expert_s={t_expert:.1f} random_steps={len(fps)} random_s={t_random:.1f} random_steps_per_s={len(fps)/t_random:.1f}')
if mode == '1' and Path(__file__).with_name('fast_equiv_0.npz').exists():
    ref = np.load(Path(__file__).with_name('fast_equiv_0.npz'))
    for k in ['expert_q', 'expert_fp', 'expert_ee', 'random_q', 'random_fp']:
        a, b = ref[k], out[k]
        same = a.shape == b.shape and np.array_equal(a, b)
        diff = float(np.max(np.abs(a - b))) if a.shape == b.shape else float('nan')
        print(f'FASTEQ compare {k}: shape {a.shape} vs {b.shape} identical={same} max_abs_diff={diff:.3g}')
