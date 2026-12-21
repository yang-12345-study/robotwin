# Summary of v12_judge.py results: overall metrics + per-source accuracy + mean p by class.
# usage: python v12_judge_report.py <results_dir>
import sys, json
from pathlib import Path
import numpy as np


def auc(y, p):
    pos, neg = p[y], p[~y]
    if not len(pos) or not len(neg):
        return float('nan')
    return float(((pos[:, None] > neg[None, :]).sum() + .5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


res = Path(sys.argv[1])
print(f'{"role":8s} {"variant":10s} {"n":>3s} {"pos":>3s} {"inv":>3s} {"acc":>5s} {"bal":>5s} {"auc":>5s} {"FP":>3s} {"FN":>3s} '
      f'{"p|pos":>5s} {"p|neg":>5s} {"sec":>5s}  per-source accuracy')
for role in ('descend', 'close', 'grasped', 'lifted'):
    for variant in ('head', 'wrist', 'head_wrist', 'hr', 'crop', 'crop_hr'):
        path = res / f'{role}_{variant}.jsonl'
        if not path.exists():
            continue
        rows = [json.loads(l) for l in open(path)]
        ok = [r for r in rows if 'p' in r]
        y = np.array([r['truth'] for r in ok], bool)
        p = np.array([r['p'] for r in ok], float)
        pred = p >= .5
        c = pred == y
        bal = (c[y].mean() + c[~y].mean()) / 2 if y.any() and (~y).any() else float('nan')
        src = {}
        for r, ci in zip(ok, c):
            src.setdefault((r['source'], 'P' if r['truth'] else 'N'), []).append(ci)
        per = ' '.join(f'{s}{t}:{sum(v)}/{len(v)}' for (s, t), v in sorted(src.items()))
        sec = np.mean([r['seconds'] for r in ok if r.get('seconds')]) if ok else float('nan')
        print(f'{role:8s} {variant:10s} {len(rows):3d} {int(y.sum()):3d} {len(rows) - len(ok):3d} {c.mean():5.2f} {bal:5.2f} '
              f'{auc(y, p):5.2f} {int((pred & ~y).sum()):3d} {int((~pred & y).sum()):3d} {p[y].mean():5.2f} {p[~y].mean():5.2f} '
              f'{sec:5.2f}  {per}')
