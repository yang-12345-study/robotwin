# Print the PPO policy action std (exp(log_std)) per action dimension over checkpoints: did exploration collapse
# before the descent was discovered?
# usage: logstd_probe.py <run_dir> [<run_dir> ...]
import sys, zipfile, io
from pathlib import Path
import torch

for run in sys.argv[1:]:
    d = Path(run) / 'phase1' / 'checkpoints'
    cks = sorted(d.glob('rl_model_*_steps.zip'), key=lambda p: int(p.stem.split('_')[2]))
    pick = [c for i, c in enumerate(cks) if i % 4 == 3 or i == len(cks) - 1]
    out = []
    for c in pick:
        with zipfile.ZipFile(c) as z:
            state = torch.load(io.BytesIO(z.read('policy.pth')), map_location='cpu')
        std = state['log_std'].exp().numpy()
        out.append(f"{int(c.stem.split('_')[2]) // 1000}k:z{std[2]:.2f}/mean{std.mean():.2f}")
    print(Path(run).name, ' '.join(out), flush=True)
