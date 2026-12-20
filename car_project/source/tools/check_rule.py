import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from stable_baselines3 import PPO
from tools.train_rule import rule_label,RuleLabels,raw_env

def observation(angle):
    a=math.radians(angle)
    return np.array([2/4.8,0,math.sin(a),math.cos(a),0,1,0]+[1,0,0,1,0,0,1]*2+[0]*6+[1,1],np.float32)
for angle,expected in [(0,[.5,0,0]),(90,[0,.5,0]),(-90,[0,-.5,0]),(180,[-.5,0,0])]:
    assert np.array_equal(rule_label(observation(angle)),expected)
o=observation(0);o[7:14]=[.65/4.8,0,0,1,0,1,0]
assert rule_label(o)[0]<0,'Close frontal pursuer must overcome goal attraction'
o[12]=0;assert rule_label(o)[0]>0,'Missing pursuer must not repel'
o[12]=1;o[13]=.9;assert rule_label(o)[0]>0,'Stale pursuer must be ignored'
o=observation(0);o[5]=0;assert np.count_nonzero(rule_label(o))==0
for angle in range(-175,180,5):
    left=rule_label(observation(angle));right=rule_label(observation(-angle))
    assert left[0]==right[0] and left[1]==-right[1] and left[2]==right[2]==0

original=PPO.load
def forbidden(*a,**kw):raise AssertionError('Pretrained teacher must never be loaded')
PPO.load=forbidden
try:
    e=RuleLabels(raw_env(2,6),123,0,'direction_keep',512,1024);e.reset(seed=123)
    masks=[];queries=[];previous=None
    for i in range(5):
        expected=rule_label(e.obs.copy())
        _,_,te,tr,info=e.step(np.zeros(3,np.float32));assert not (te or tr)
        masks.append(info['teacher_mask']);queries.append(info['teacher_query'])
        if i==0:assert np.array_equal(info['teacher_action'],expected);previous=expected
        if i==1:assert np.array_equal(info['teacher_action'],previous)
        assert info['teacher_override']==0
    assert masks==[1,1,0,0,0] and queries==[1,0,0,0,0]
    e.close()
finally:PPO.load=original
print('PASS cardinal/mirror directions, repulsion, missing/stale masks, label alignment, 2+3, zero pretrained loading')
