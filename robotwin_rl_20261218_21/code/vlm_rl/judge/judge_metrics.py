# Metrics for stage_judge.py outputs. usage: python judge_metrics.py <result.jsonl> ...
import sys, json
import numpy as np

def auc(y, p):
    pos, neg = p[y], p[~y]
    if not len(pos) or not len(neg):
        return None
    wins = (pos[:, None] > neg[None, :]).sum() + .5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))

print(f'{"file":44s} {"n":>3s} {"pos":>3s} {"inv":>3s} {"acc":>5s} {"bal":>5s} {"auc":>5s} {"brier":>5s} {"FP":>3s} {"FN":>3s} {"maj":>5s}')
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path, encoding='utf8')]
    ok = [r for r in rows if 'p' in r]
    y = np.array([r['truth'] for r in ok], bool)
    p = np.array([r['p'] for r in ok], float)
    pred = p >= .5
    correct = pred == y
    bal = (correct[y].mean() + correct[~y].mean()) / 2 if y.any() and (~y).any() else float('nan')
    a = auc(y, p)
    print(f'{path.split("/")[-1][:44]:44s} {len(rows):3d} {int(y.sum()):3d} {len(rows) - len(ok):3d} '
          f'{correct.mean():5.2f} {bal:5.2f} {(a if a is not None else float("nan")):5.2f} {((p - y) ** 2).mean():5.3f} '
          f'{int((pred & ~y).sum()):3d} {int((~pred & y).sum()):3d} {max(y.mean(), 1 - y.mean()):5.2f}')
