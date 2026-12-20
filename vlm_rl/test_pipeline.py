from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from robotwin_env import RoboTwinEnv
from collect import collect
from offline import metrics,score
from train_ppo import train

class Fixture:
    def __init__(self, task, seed):
        self.q = np.zeros(14,np.float32)
        self.eval_success = False
        self.step_lim = 8
        self.take_action_cnt = 0
        self.plan_success = True

    def get_obs(self):
        image = np.full((64,64,3),int(abs(self.q[0])*100),np.uint8)
        return dict(joint_action=dict(vector=self.q),observation=dict(head_camera=dict(rgb=image)))

    def play_once(self):
        for i in range(1,6):
            self.q[0] = .1*i
            self._take_picture()

    def check_success(self):
        return self.q[0] >= .49

    def take_action(self,target,action_type):
        assert action_type=='qpos'
        self.q = target.copy()
        self.take_action_cnt += 1
        self.eval_success = bool(self.check_success())

    def close_env(self):
        pass

class Stub:
    def ask(self,prompt,images):
        assert 'outcomes' not in prompt and 'executed' not in prompt
        if 'Forecast' in prompt:
            assert [p.name for p in images] == ['0.png','1.png','2.png']
            return dict(A=.5,B=.4,C=.2)
        if 'Choose' in prompt:
            assert not images
            return dict(choice='A')
        assert len(images)==2 and images[0].name=='2.png' and images[1].name=='5.png'
        return dict(p=.1,reason='fixture')

class Checks(unittest.TestCase):
    def test_replay(self):
        with TemporaryDirectory() as tmp:
            case = collect('adjust_bottle',42,tmp,3,Fixture)
            for role in ["visual","judge","predict","choice"]:
                single=metrics([score(case,Stub(),role)])
                self.assertIn(role,single)
                if role in ("visual","judge"):
                    self.assertNotIn("predict",single)
            row = score(case,Stub())
            self.assertEqual(metrics([row])['positives'],1)
            self.assertEqual(metrics([row])['visual']['balanced_accuracy'],.5)
            self.assertTrue((case/'expert/clip.mp4').stat().st_size>0)

    def test_ppo(self):
        with TemporaryDirectory() as tmp:
            env = RoboTwinEnv('fixture',Fixture)
            self.assertEqual(train(env,Path(tmp)/'ppo',64,42,2)['steps'],64)
            env.close()

    def test_success_at_limit(self):
        env = RoboTwinEnv('fixture',Fixture)
        env.reset(seed=0)
        env.engine.step_lim = 1
        env.q[0]=.48
        self.assertEqual(env.step(np.ones(14))[1:4],(1.,True,False))
        env.close()

    def test_bad_probabilities(self):
        from client import probability
        for bad in [True,-.5,2,float('nan'),'1']:
            self.assertRaises(ValueError,probability,bad)
