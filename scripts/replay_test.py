from robotwin_env import native,read
import contextlib,io,time,json,numpy as np,sys
from pathlib import Path
root=Path(__file__).resolve().parent
case=json.loads((root/'transfer/official_cases/adjust_bottle_0/case.json').read_text())
pre=np.array(case['prefix_targets']); chunk=np.array(case['candidates']['B'])
def point(e):return np.round(e.bottle.get_functional_point(0)[:3],4).tolist()
def run(e,seq):
 with contextlib.redirect_stdout(io.StringIO()):
  for q in seq:
   e.take_action(q.copy(), action_type='qpos')
   if e.eval_success:break
if __name__=='__main__':
 for seed in map(int,sys.argv[1:]):
  t=time.time(); e=native('adjust_bottle',seed)
  print('START',seed,e.qpose_tag,e.model_id,point(e),[k for k in dir(e.scene.physx_system) if 'pack' in k],time.time()-t)
  if not e.qpose_tag:
   run(e,pre);print('PREFIX',seed,point(e),e.take_action_cnt,time.time()-t)
   run(e,chunk);print('END',seed,point(e),e.eval_success,time.time()-t)
  e.close_env()
