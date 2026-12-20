import argparse, json
from pathlib import Path
import numpy as np
from client import Client
from predictor import Predictor
from selector import Selector
from discriminator import Discriminator
from robotwin_env import TASKS


def score(path, client, role="all"):
    case = json.loads((path/'case.json').read_text())
    cut, options = case['cut'], case['candidates']
    if set(options) != set('ABC') or case['outcomes'].keys() != options.keys():
        raise ValueError('incomplete replay')
    with np.load(path/'A'/'states.npz') as states:
        q = states['q'][cut].tolist()
    before = dict(image=path/'A'/f'{cut}.png', q=q, goal=TASKS[case['task']])
    history = [path/'A'/f'{j}.png' for j in range(max(0,cut-2), cut)]
    result = dict(task=case["task"],seed=case["seed"],truth=case["outcomes"])
    for key, seq in options.items():
        n = case['executed'][key]
        with np.load(path/key/'states.npz') as states:
            if not 0<n<=len(seq) or len(states['success'])!=cut+n+1 or bool(states['success'][-1])!=case['outcomes'][key]:
                raise ValueError('trajectory label mismatch')

    if role in ("all","predict","choice"):
        pred = Predictor(client).predict(before,history,options)
        result.update(predict=pred,argmax=max(pred,key=pred.get))
        if role in ("all","choice"):
            result["choice"] = Selector(client).select(options,pred)
    for mode in ("visual","judge"):
        if role not in ("all",mode):
            continue
        result[mode] = {}
        for key,seq in options.items():
            n = case["executed"][key]
            actions = seq[:n] if mode=="judge" else None
            result[mode][key] = Discriminator(client).judge(before,path/key/f"{cut+n}.png",actions)
    return result


def metrics(rows):
    y = np.array([r['truth'][k] for r in rows for k in 'ABC'],dtype=bool)
    result = dict(layouts=len(rows), positives=int(y.sum()), negatives=int((~y).sum()))
    for role in ['predict','visual','judge']:
        if role not in rows[0]:
            continue
        p = np.array([r[role][k] if role=='predict' else r[role][k]['p'] for r in rows for k in 'ABC'])
        correct = (p>=.5)==y
        result[role] = dict(accuracy=float(correct.mean()),brier=float(((p-y)**2).mean()),
            balanced_accuracy=float((correct[y].mean()+correct[~y].mean())/2) if y.any() and not y.all() else None,
            false_success=int((~correct & ~y).sum()))
    mixed = [r for r in rows if len(set(r['truth'].values()))==2]
    result['mixed_layouts'] = len(mixed)
    for role in ['choice','argmax']:
        if role not in rows[0]:
            continue
        result[role] = float(np.mean([r['truth'][r[role]] for r in mixed])) if mixed else None
    result['random_expected'] = float(np.mean([v for r in mixed for v in r['truth'].values()])) if mixed else None
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument("--role",choices=["all","predict","visual","judge","choice"],default="all")
    a = parser.parse_args()
    paths = sorted(a.root.glob('*/case.json'))
    if not paths:
        parser.error('No labeled cases')
    client = Client()
    rows = []
    with a.output.open('x',encoding='utf8') as log:
        for path in paths:
            client.calls.clear()
            try:
                row = score(path.parent,client,a.role)
                rows.append(row)
            except Exception as exc:
                row = dict(error=str(exc),case=str(path))
            print(json.dumps(dict(**row,calls=client.calls)),file=log,flush=True)
        report = {t:metrics([r for r in rows if r['task']==t]) for t in {r['task'] for r in rows}}
        print(json.dumps(dict(total=len(paths),invalid=len(paths)-len(rows),report=report)),file=log)
        print(report)
        if len(rows)!=len(paths):
            raise SystemExit('Invalid cases, inspect log')
