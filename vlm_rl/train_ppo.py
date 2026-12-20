import argparse, json, time
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from robotwin_env import RoboTwinEnv, TASKS


def train(env, out, steps, seed, evaluations):
    out = Path(out).resolve()
    if steps < 32 or steps % 32 or evaluations < 1:
        raise ValueError('use complete 32-step batches and at least one evaluation')
    out.mkdir(parents=True, exist_ok=False)
    model = PPO('MlpPolicy',env,n_steps=32,batch_size=32,seed=seed,device='cpu')
    initial = model.policy.parameters_to_vector().copy()
    start = time.monotonic()
    model.learn(steps)
    elapsed = time.monotonic()-start
    final = model.policy.parameters_to_vector()
    if not np.isfinite(final).all() or np.array_equal(initial,final):
        raise RuntimeError('invalid or unchanged policy')
    model.save(out/'policy')
    restored = PPO.load(out/'policy',device='cpu')
    results = []
    for layout in range(1000000,1000000+evaluations):
        state,_ = env.reset(seed=layout)
        np.testing.assert_allclose(model.predict(state,deterministic=True)[0],
                                   restored.predict(state,deterministic=True)[0])
        while True:
            state,_,done,timeout,info = env.step(restored.predict(state,deterministic=True)[0])
            if done or timeout:
                results.append(dict(seed=layout,success=done,steps=info['step']))
                break
    summary = dict(task=env.task,seed=seed,steps=model.num_timesteps,training_seconds=elapsed,
                   success_rate=float(np.mean([x['success'] for x in results])),episodes=results)
    (out/'evaluation.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task',choices=TASKS)
    p.add_argument('output')
    p.add_argument('--steps',type=int,default=1024)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--eval',type=int,default=5)
    a = p.parse_args()
    env = RoboTwinEnv(a.task)
    try:
        print(train(env,a.output,a.steps,a.seed,a.eval))
    finally:
        env.close()
