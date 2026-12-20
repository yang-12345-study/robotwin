import argparse, json, sys, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from stable_baselines3 import PPO
from tools.train_a1 import evaluate
from tools.train_optimization import TEST_SEED

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--pursuers', type=int, required=True)
    p.add_argument('--tier', type=int, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(); torch.set_num_threads(1); a.out.mkdir(parents=True, exist_ok=True)
    assert not (a.out / 'complete.json').exists()
    try:
        model = PPO.load(ROOT / f'teachers/1v{a.pursuers}_D3_pure.zip', device='cpu')
        r = evaluate(model, a.pursuers, a.tier, range(TEST_SEED, TEST_SEED + 500), a.out / 'test_final/summary.json')
        r['policy_role'] = 'frozen_D3_teacher_executed_directly'
        (a.out / 'test_final/summary.json').write_text(json.dumps(r, indent=2))
        (a.out / 'complete.json').write_text(json.dumps(dict(test_success_rate=r['success_rate'], episodes=500)))
    except BaseException:
        (a.out / 'failed.json').write_text(json.dumps(dict(traceback=traceback.format_exc()))); raise
