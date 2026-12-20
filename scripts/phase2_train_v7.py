"""Phase 2 PPO for adjust_bottle: grasp and lift, warm-started from phase-1 mirror policy."""
import argparse, functools, json, time
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from phase1_train_v6 import MirrorMixin, DescentEnv, NormalizedPolicy
from phase1_train_v3 import evaluate, CurriculumEnv

class Phase2V4Env(MirrorMixin, CurriculumEnv):
    def __init__(self, horizon, arm_only=True):
        super().__init__(2, horizon, arm_only)

class Phase2V5Env(MirrorMixin, DescentEnv):
    def __init__(self, horizon, arm_only=True):
        super().__init__(2, horizon, arm_only)

def make_phase2(horizon, arm_only, base):
    if not arm_only:
        raise ValueError("phase2 requires --arm-only")
    return (Phase2V5Env if base == "v5" else Phase2V4Env)(horizon, arm_only)

class Phase2Curve(BaseCallback):
    def __init__(self, env, normalizer, every, count, path):
        super().__init__(); self.env=env; self.normalizer=normalizer; self.every=every; self.count=count; self.path=path; self.next=every
    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            r=evaluate(NormalizedPolicy(self.model,self.normalizer), self.env, self.count, base=1500000)
            row=dict(step=self.num_timesteps, stage_success_rate=r["stage_success_rate"], official_success_rate=r["official_success_rate"],
                     mean_final_distance=float(np.mean([e["distance"] for e in r["evaluations"]])),
                     mean_height_gain=float(np.mean([e["bottle_height"] for e in r["evaluations"]])))
            with open(self.path,"a") as f: f.write(json.dumps(row)+"\n")
            print("CURVE",json.dumps(row),flush=True)
        return True

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--steps",type=int,default=400000)
    p.add_argument("--n-envs",type=int,default=8)
    p.add_argument("--rollout-total",type=int,default=2048)
    p.add_argument("--batch",type=int,default=256)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--horizon",type=int,default=160)
    p.add_argument("--eval",type=int,default=10)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--arm-only",action="store_true")
    p.add_argument("--base",choices=["v4","v5"],default="v4")
    p.add_argument("--eval-every",type=int,default=20000)
    p.add_argument("--curve-eval",type=int,default=5)
    args=p.parse_args()
    source=args.source.resolve(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    (out/"config.json").write_text(json.dumps(vars(args),default=str,indent=2))
    n_steps=args.rollout_total//args.n_envs
    if n_steps*args.n_envs != args.rollout_total or args.rollout_total % args.batch:
        p.error("rollout-total must be divisible by n-envs and batch")
    venv=make_vec_env(functools.partial(make_phase2,args.horizon,args.arm_only,args.base),n_envs=args.n_envs,seed=args.seed,vec_env_cls=SubprocVecEnv,vec_env_kwargs=dict(start_method="spawn"))
    source_norm=source/"vecnormalize.pkl"
    venv=VecNormalize.load(str(source_norm), venv)
    venv.training=True; venv.norm_reward=True
    eval_env=make_phase2(args.horizon,args.arm_only,args.base)
    try:
        model=PPO.load(str(source/"policy.zip"),env=venv,device="cpu")
        model.learning_rate=args.lr
        model.n_steps=n_steps; model.batch_size=args.batch
        cb=[CheckpointCallback(max(1,20480//args.n_envs),str(out/"checkpoints"),save_vecnormalize=True),
            Phase2Curve(eval_env,venv,args.eval_every,args.curve_eval,out/"curve.jsonl")]
        print(f"phase2 warm start from {source} steps={args.steps} envs={args.n_envs} rollout={args.rollout_total}",flush=True)
        start=time.monotonic(); model.learn(args.steps,callback=cb); elapsed=time.monotonic()-start
        model.save(out/"policy.zip"); venv.save(str(out/"vecnormalize.pkl"))
        restored=PPO.load(str(out/"policy.zip"),device="cpu")
        result=dict(phase=2,steps=model.num_timesteps,training_seconds=elapsed,**evaluate(NormalizedPolicy(restored,venv),eval_env,args.eval))
        (out/"evaluation.json").write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True)
    finally:
        venv.close(); eval_env.close()
if __name__=="__main__": main()

