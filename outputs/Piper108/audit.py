from pathlib import Path
from league_score import corners,rot,inside
from scipy.spatial.transform import Rotation as R
import numpy as np,json,csv
rows=[]
def classify(s,b):
 xyz=s[:,:,:3,None].transpose(0,1,3,2)+corners@R.from_quat(s[:,:,[4,5,6,3]].reshape(-1,4)).as_matrix().transpose(0,2,1).reshape(len(s),s.shape[1],3,3)
 xy=(abs((xyz[:,:,:,:2]-b['xy'])@rot)<np.array(b['dims'][:2])/2-.003).all((0,2,3))
 z=(xyz[:,:,:,2].min((0,2))>-.01716883)&(xyz[:,:,:,2].max((0,2))<-.01816883+b['dims'][2])
 return np.array([xy,z,(np.linalg.norm(s[:,:,7:10],axis=2)<.01).all(0),(np.linalg.norm(s[:,:,10:13],axis=2)<.15).all(0)])
for f in sorted(Path().glob('run???.json')):
 for g in json.load(open(f)):
  d=Path(g['run']);r=json.load(open(d/'result.json'));b=r['box'];s=np.array([r['final']]);final=classify(s,b)
  assert final.all(0).sum()==g['final']
  a=dict(name=d.name,n=g['n'],won=g['success'],lift=g['lift'],stable=g['stable'],final=g['final'],geometry=final[:2].all(0).sum(),error=g['error'])
  if not g['error']:
   m=np.load(d/'motion.npz');snap=classify(m['settle'][-120:],b)
   assert (snap&final).all(0).sum()==g['stable']
   a.update(dict(zip(['xy','height','linear','angular'],(~(snap&final)).sum(1))))
  rows.append(a)
with open('audit.csv','w') as fp:
 w=csv.DictWriter(fp,list(rows[0])[:8]+['xy','height','linear','angular']);w.writeheader();w.writerows(rows)
