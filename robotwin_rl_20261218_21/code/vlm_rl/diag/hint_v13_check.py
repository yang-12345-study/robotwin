# Offline checks for staged_hint_v13.py / vlm_hint.py (no training).
#  A. online crop == offline crop (diag/judge_v12c_20261221, same layout, same deterministic policy, no hints)
#  B. online judge p == offline few-shot p on stored crops (results_fewshot/descend_crop.jsonl)
#  C. hint mechanics per mode on stuck policies (s2 hovers, s5 does not close) and a successful one (s0)
# usage: hint_v13_check.py <part: A|B|C> [mode]
import sys, json, pickle, time, os
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import numpy as np
import cv2
from stable_baselines3 import PPO
import vlm_hint
import staged_hint_v13 as v13

part = sys.argv[1]
RUNS = HERE / 'runs'
CROPS = HERE / 'diag' / 'judge_v12c_20261221'


def policy(seed):
    d = RUNS / f'staged_v12_s{seed}_fast_20261221' / 'staged'
    return PPO.load(d / 'policy.zip', device='cpu'), pickle.load(open(d / 'vecnormalize.pkl', 'rb'))


if part == 'A':
    env = v13.make_env(250, mode='truth', budget=0)        # hint machinery on, but no hints
    model, norm = policy(2)
    obs, _ = env.reset(seed=1800001)
    worst = 0
    for step in range(0, 51):
        if step in (0, 25, 50):
            online = vlm_hint.crop_head(env.engine)
            stored = cv2.imread(str(CROPS / 's2' / f'1800001_{step:03d}_crop.png'))[:, :, ::-1]
            diff = int(np.abs(online.astype(int) - stored.astype(int)).max())
            same_png = vlm_hint.png_b64(online) == __import__('base64').b64encode((CROPS / 's2' / f'1800001_{step:03d}_crop.png').read_bytes()).decode()
            worst = max(worst, diff)
            print(f'CROP step {step} max_abs_diff {diff} identical_png {same_png}', flush=True)
        a, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        obs, *_ = env.step(a)
    print('A_RESULT', 'PASS' if worst == 0 else f'FAIL max diff {worst}')
    env.close()

elif part == 'B':
    judge = vlm_hint.DescendJudge()
    rows = [json.loads(l) for l in open(CROPS / 'results_fewshot' / 'descend_crop.jsonl')]
    rows = [r for r in rows if 'p' in r]
    pick = rows[::12][:8]
    same = 0
    for r in pick:
        data = __import__('base64').b64encode((CROPS / r['source'] / f"{r['stem']}_crop.png").read_bytes()).decode()
        p, reason, sec, raw = judge.ask_b64(data, r['arm'])
        same += p == r['p']
        print(f"JUDGE {r['source']}/{r['stem']} truth {r['truth']} offline {r['p']} online {p} sec {sec:.2f}", flush=True)
    print('B_RESULT', f'{same}/{len(pick)} identical p')

else:
    mode = sys.argv[2]
    log_dir = Path('/tmp/hint_v13_check') / mode
    for src, layout in ((2, 1800001), (5, 1800001), (0, 1800001), (2, 1800008), (5, 1800008)):
        env = v13.make_env(250, mode=mode, log_dir=str(log_dir), hint_seed=7)
        model, norm = policy(src)
        obs, _ = env.reset(seed=layout)
        events, stage, t0 = [], 0, time.monotonic()
        term = trunc = False
        while not (term or trunc):
            a, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            if 'hint' in info and (not events or events[-1][0] != info['hint'] or events[-1][2] != info['step'] - 1):
                events.append([info['hint'], info['step'], info['step']])
            elif 'hint' in info:
                events[-1][2] = info['step']
            if info['stage'] != stage:
                events.append([f"stage{info['stage']}", info['step'], info['step']])
                stage = info['stage']
        print(f"ROLL mode {mode} policy s{src} layout {layout} success {info['official_success']} failure {info['failure']} "
              f"max_stage {info['max_stage']} steps {info['step']} calls {info['hint_calls']} wall {time.monotonic() - t0:.1f}s | "
              + ' '.join(f'{k}@{a}-{b}' if k in ('descend', 'close') else f'{k}@{a}' for k, a, b in events), flush=True)
        env.close()
    for f in sorted(log_dir.glob('*.jsonl')):
        for line in open(f):
            r = json.loads(line)
            print('HINT', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ('reason', 'pid')})
