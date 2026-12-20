import os,sys,json,time,hashlib,math,concurrent.futures,collections
from pathlib import Path
ROOT=Path('/data/zyb_z/experiments/a1_full_labels_2plus3_20261122')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from tools.train_a1 import raw_env
from model2_base_v2 import model2_v2_base_action
from mujoco_env.episode_logging import outcome
OUT=ROOT/'reports/rule_teacher_eval_20261122'
def worker(job):
    n,t,part=job
    torch.set_num_threads(1)
    env=raw_env(n,t,test=True)
    rows=[];start=time.time()
    out=OUT/f'1v{n}_D{t}_part{part}.jsonl'
    with out.open('w',buffering=1) as f:
        for k in range(part*25,(part+1)*25):
            seed=1940000000+k
            obs,_=env.reset(seed=seed)
            env._v2_last_goal_bearing=0.
            ret=0.;steps=0;boundary_steps=0
            while True:
                a=model2_v2_base_action(env,avoid_gain=.45,safe_radius=2.8)
                assert a.shape==(3,) and np.isfinite(a).all() and (np.abs(a)<=1).all()
                v2=getattr(env,'_v2_output',None)
                boundary_steps+=int(v2 is not None and bool(v2.safety_state.get('active',False)))
                obs,r,terminated,truncated,info=env.step(a)
                ret+=float(r);steps+=1
                if terminated or truncated:break
            state=env._get_states()
            row=dict(seed=seed,outcome=outcome(info),steps=steps,return_=ret,
                     sim_seconds=steps*.05,boundary_active_steps=boundary_steps,
                     final_goal_distance=float(np.linalg.norm(np.asarray(state[0])-np.asarray(env.params.goal_pos))),
                     final_nearest_pursuer=float(min(np.linalg.norm(np.asarray(state[0])-np.asarray(x)) for x in state[2][:n])),
                     terminated=bool(terminated),truncated=bool(truncated))
            assert row['outcome'] in ['goal','caught','oob','timeout']
            rows.append(row);f.write(json.dumps(row)+'\n')
    env.close()
    return dict(pursuers=n,tier=t,part=part,rows=rows,elapsed=time.time()-start)
def interval(k,n):
    z=1.95996398454;p=k/n;den=1+z*z/n
    c=(p+z*z/(2*n))/den;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0,c-h),min(1,c+h)]
def main():
    OUT.mkdir(parents=True,exist_ok=False)
    cfg=dict(teacher='model2_v2_base_action',avoid_gain=.45,safe_radius=2.8,
        cases=['1v1_D1','1v2_D3'],episodes_per_case=100,seeds=[1940000000,1940000099],
        distribution='formation_v6_test',goal_radius=.3,capture_radius=.6,max_steps=3000,
        action_query_period_steps=1,residual=False,student=False,
        action_pipeline='rule_base_with_soft_boundary_recovery -> common_projection -> common_heading -> drive',
        extra_residual_hard_boundary_shield=False,
        teacher_information='29D observation plus fused ego pose and boundary safety state',
        environment_protocol=json.loads((ROOT/'protocol.json').read_text()),
        hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
                ['vendor/common/model2_base_v2.py','vendor/common/direct_field_goal.py',
                 'vendor/source/isaac_car_1v2_mecanum_heading_env_v4.py','tools/train_a1.py']})
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2))
    started=time.time();allrows=collections.defaultdict(list)
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        jobs=[(n,t,p) for n,t in [(1,1),(2,3)] for p in range(4)]
        for result in ex.map(worker,jobs):
            allrows[f"1v{result['pursuers']}_D{result['tier']}"]+=result['rows']
    summary={}
    for name,rows in allrows.items():
        rows.sort(key=lambda x:x['seed'])
        assert len(rows)==100 and len({r['seed'] for r in rows})==100
        counts=collections.Counter(r['outcome'] for r in rows)
        summary[name]=dict(episodes=len(rows),success_rate=counts['goal']/len(rows),
            wilson_95=interval(counts['goal'],len(rows)),
            outcomes={k:counts[k] for k in ['goal','caught','oob','timeout']},
            mean_steps=float(np.mean([r['steps'] for r in rows])),
            mean_sim_seconds=float(np.mean([r['sim_seconds'] for r in rows])),
            mean_return=float(np.mean([r['return_'] for r in rows])))
        (OUT/f'{name}_episodes.json').write_text(json.dumps(rows,indent=2))
    result=dict(status='complete',elapsed_seconds=time.time()-started,results=summary)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()

