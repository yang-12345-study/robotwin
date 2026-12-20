"""Sensor-only weak geometric direction teacher; no pretrained teacher is loaded."""
import argparse,json,sys,time,traceback,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.train_optimization import ExperimentLabels,OptimizationPPO,Recorder,TEST_SEED
from tools.train_a1 import raw_env,LabelBuffer,evaluate
from mujoco_env.episode_logging import EpisodeStats
from stable_baselines3.common.vec_env import SubprocVecEnv,VecMonitor
from stable_baselines3.common.logger import configure

RULE=dict(goal_gain=.7,repulsion_gain=1.5,repulsion_radius_m=1.8,min_confidence=.2,
          max_age_s=.5,direction_deadband=.15,range_scale_m=4.8,yaw='unsupervised_zero_mask',
          information='only student 29D fused sensor observation; no info truth',
          strength='simple fixed heuristic; actual competence measured separately')

def rule_label(obs):
    o=np.asarray(obs,np.float32)
    if o.shape!=(29,) or not np.isfinite(o).all():raise ValueError('Expected finite obs29')
    v=np.zeros(2,dtype=np.float64)
    for start,is_goal in [(0,True),(7,False),(14,False)]:
        a=o[start:start+7]
        if a[5]<RULE['min_confidence'] or a[6]>RULE['max_age_s']:continue
        u=np.array([a[3],a[2]],float);norm=np.linalg.norm(u)
        if norm<1e-6:continue
        u/=norm;d=float(a[0])*RULE['range_scale_m']
        weight=RULE['goal_gain'] if is_goal else -RULE['repulsion_gain']*max(0.,1.-d/RULE['repulsion_radius_m'])*float(a[5])
        v+=weight*u
    length=np.linalg.norm(v)
    if length>1e-6:v/=length
    else:v[:]=0
    result=np.zeros(3,np.float32)
    result[:2]=np.where(np.abs(v)>RULE['direction_deadband'],np.sign(v)*.5,0.)
    return result

class RuleTeacher:
    def predict(self,obs,deterministic=True):return rule_label(obs),None

class RuleLabels(ExperimentLabels):
    def __init__(self,env,seed,rank,arm,start,end):
        # ppo_only initialization deliberately avoids ANY pretrained-model loading.
        super().__init__(env,None,seed,rank,4,'ppo_only',start,end)
        self.arm=arm;self.teacher=RuleTeacher()

def factory(n,tier,seed,rank,arm,start,end):
    def make():
        e=RuleLabels(raw_env(n,tier),seed,rank,arm,start,end)
        e.reset(seed=seed+rank*10000);return EpisodeStats(e)
    return make

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['direction_keep','direction_fade'],default='direction_keep')
    p.add_argument('--pursuers',type=int,required=True);p.add_argument('--tier',type=int,required=True)
    p.add_argument('--seed',type=int,default=2026112300);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1000000);p.add_argument('--eval-every',type=int,default=50000)
    p.add_argument('--eval-episodes',type=int,default=100);p.add_argument('--final-episodes',type=int,default=500)
    p.add_argument('--fade-start',type=int,default=300000);p.add_argument('--fade-end',type=int,default=400000)
    p.add_argument('--teacher-eval',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'config.json').exists():raise RuntimeError('Refuse overwrite')
    coefficient=.3755010297332426 if a.pursuers==1 else .37004054800835806
    cfg={**vars(a),'out':str(a.out),'teacher':RULE,'bc_coef':coefficient,'student_executes_all':True,
         'parent_protocol':json.loads((ROOT/'optimization_protocol.json').read_text()),
         'source_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2))
    if a.teacher_eval:
        r=evaluate(RuleTeacher(),a.pursuers,a.tier,range(TEST_SEED,TEST_SEED+a.final_episodes),a.out/'test_final/summary.json')
        r['policy_role']='fixed_rule_executed_at_half_normalized_speed; diagnostic realization of direction labels'
        (a.out/'test_final/summary.json').write_text(json.dumps(r,indent=2))
        (a.out/'complete.json').write_text(json.dumps(dict(test_success_rate=r['success_rate'])));return
    env=VecMonitor(SubprocVecEnv([factory(a.pursuers,a.tier,a.seed,i,a.arm,a.fade_start,a.fade_end) for i in range(4)],start_method='spawn'),filename=str(a.out/'monitor.csv'))
    m=OptimizationPPO('MlpPolicy',env,experiment_arm=a.arm,bc_coef=coefficient,rollout_buffer_class=LabelBuffer,
        device='cpu',seed=a.seed,n_steps=128,batch_size=128,n_epochs=6,learning_rate=3e-4,gamma=.997,gae_lambda=.95,
        ent_coef=.01,policy_kwargs={'net_arch':[128,128]},verbose=0)
    m.set_logger(configure(str(a.out/'ppo_metrics'),['csv','json']))
    cb=Recorder(a.out,a.pursuers,a.tier,arm=a.arm,eval_every=a.eval_every,eval_episodes=a.eval_episodes,
                fade=a.arm=='direction_fade',end=a.fade_end)
    try:
        m.learn(a.steps,callback=cb);m.save(a.out/'final');m.save(a.out/'latest')
        assert m.bc_updates>0 and all(torch.isfinite(v).all() for v in m.policy.state_dict().values())
        loaded=OptimizationPPO.load(a.out/'final',device='cpu');o=env.reset()
        assert np.array_equal(m.predict(o,deterministic=True)[0],loaded.predict(o,deterministic=True)[0])
        (a.out/'train_complete.json').write_text(json.dumps(dict(steps=m.num_timesteps,bc_updates=m.bc_updates,
            labels=cb.labels,queries=cb.queries,overrides=0,reload_verified=True,post_withdrawal_bc_updates=cb.last_bc)))
        r=evaluate(loaded,a.pursuers,a.tier,range(TEST_SEED,TEST_SEED+a.final_episodes),a.out/'test_final/summary.json')
        (a.out/'complete.json').write_text(json.dumps(dict(steps=m.num_timesteps,test_success_rate=r['success_rate'],test_episodes=a.final_episodes)))
    except BaseException:
        (a.out/'failed.json').write_text(json.dumps(dict(traceback=traceback.format_exc())));raise
    finally:env.close()

if __name__=='__main__':main()
