import numpy as np,json,csv
from scipy.signal import savgol_filter
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import itertools
box=json.load(open('../Observe/settings.json'))['box']
rot=R.from_euler('z',box['angle'],degrees=True).as_matrix()[:2,:2]
corners=np.array(list(itertools.product([-.0125,.0125],repeat=3)))
def inside(states):
 xyz=states[:,:,:3,None].transpose(0,1,3,2)+corners@R.from_quat(states[:,:,[4,5,6,3]].reshape(-1,4)).as_matrix().transpose(0,2,1).reshape(len(states),states.shape[1],3,3)
 return ((np.abs((xyz[:,:,:,:2]-box['xy'])@rot)<(np.array(box['dims'][:2])/2-.003)).all((0,2,3))&(xyz[:,:,:,2].min((0,2))>-.01716883)&(xyz[:,:,:,2].max((0,2))<-.01816883+box['dims'][2])&(np.linalg.norm(states[:,:,7:10],axis=2)<.01).all(0)&(np.linalg.norm(states[:,:,10:13],axis=2)<.15).all(0))
import torch
import learn
prev=torch.load('../GridMulti/PPO.pt',weights_only=True)
updates=list(map(json.loads,Path('progress.jsonl').read_text().splitlines()))
for i,e in enumerate(updates,1):
 w=torch.load(f'actor{i}.pt',weights_only=True)
 assert all(torch.isfinite(v).all() for v in w.values())
 assert any(not torch.equal(v,prev[k]) for k,v in w.items())
 prev=w
pi=learn.net(3,4);pi.load_state_dict(prev)
rows=[]
for file in sorted(Path().glob('*_?/result.json')):
 d=file.parent
 r=json.load(open(file));a=r['picks'];n=len(r['slots'])
 assert len(set(r['slots']))==n
 st=np.load(d/'motion.npz')['settle']
 ok=lift=0
 for i,p in enumerate(a):
  if 'inside' not in p:continue
  b=np.where(inside(st[i*240+120:i*240+240]))[0].tolist()
  assert b==p['inside']
  lift+=int(p['lift']>.07)
  ok+=int(p['lift']>.07 and p['id'] in b)
  x=np.array(p['initial'])
  for j,u in enumerate(p['updates']):
   dx=u['obs']-x;res=np.array(u['residual'])
   if d.name.startswith('Drop'):assert np.allclose(learn.action(pi,dx,j),res,atol=1e-8)
   x+=.65*dx+res
   assert np.allclose(x,u['target'],atol=1e-8)
 final=int(inside(np.array([r['final']])).sum())
 rows.append(dict(name=d.name,n=n,seen=a[0]['count'] if a else 0,lifts=lift,settled=ok,final=final,mm=round(np.mean([p['mm'] for p in a if 'mm' in p]),4) if a else None,error=r.get('error','')))
with open('results.csv','w') as f:
 w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
for key in ('Drop',):
 e=[r for r in rows if r['name'].startswith(key)]
 if e:print(key,len(e),sum(r['lifts'] for r in e),sum(r['settled'] for r in e),sum(r['final'] for r in e),np.mean([r['mm'] for r in e if r['mm']!=None]))
