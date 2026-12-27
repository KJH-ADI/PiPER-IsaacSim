from pathlib import Path
import json,hashlib,numpy as np
from learn import load,action
models=load()
cases=json.load(open('schedule.json'))
train=json.load(open('../ObserveNoise/schedule.json'))
assert not any(c['xy']==t['xy'] for c in cases for t in train)
n=0
for j in range(0,36,4):
 cs=cases[j:j+4]
 assert len(set((tuple(c['xy']),c['yaw'],c['seed']) for c in cs))==1
 for c in cs:
  f=Path('trials')/('%02d_1'%c['scene'])/'result.json'
  a=json.loads(f.read_text());g=c['group']
  if g in models:
   target=np.array(a['initial']['xy'])
   for i,u in enumerate(a['updates']):
    delta=np.array(u['obs']['center'][:2])-target
    move=action(models[g],delta,i%3)
    assert np.allclose(move,u['residual'],atol=1e-8)
    target=target+.65*delta+move
    assert np.allclose(target,u['target'],atol=1e-8)
    n+=1
print('matched',n)
files=['schedule.json','learn.py','learn_test.py','test.py','noise.py','plan.py','PPO.pt','SAC.pt','results.csv']
Path('hashes.txt').write_text(''.join(hashlib.sha256(Path(f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files))
