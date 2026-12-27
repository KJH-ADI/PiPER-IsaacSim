import numpy as np,json,csv
from scipy.signal import savgol_filter
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import itertools
box=json.load(open(Path(__file__).resolve().parent.parent/'Observe/settings.json'))['box']
rot=R.from_euler('z',box['angle'],degrees=True).as_matrix()[:2,:2]
corners=np.array(list(itertools.product([-.0125,.0125],repeat=3)))
def inside(states,box):
 xyz=states[:,:,:3,None].transpose(0,1,3,2)+corners@R.from_quat(states[:,:,[4,5,6,3]].reshape(-1,4)).as_matrix().transpose(0,2,1).reshape(len(states),states.shape[1],3,3)
 return ((np.abs((xyz[:,:,:,:2]-box['xy'])@rot)<(np.array(box['dims'][:2])/2-.003)).all((0,2,3))&(xyz[:,:,:,2].min((0,2))>-.01716883)&(xyz[:,:,:,2].max((0,2))<-.01816883+box['dims'][2])&(np.linalg.norm(states[:,:,7:10],axis=2)<.01).all(0)&(np.linalg.norm(states[:,:,10:13],axis=2)<.15).all(0))
def grade(d):
 r=json.loads((d/'result.json').read_text());n=len(r['slots']);p=r['picks']
 z=np.load(d/'motion.npz')['settle']
 ok=[a for a in p if 'inside' in a]
 for j,a in enumerate(ok):
  assert np.where(inside(z[120*j:120*j+120],r['box']))[0].tolist()==a['inside']
 fin=inside(np.array([r['final']]),r['box'])
 stable=fin & inside(z[120*(len(ok)-1):120*len(ok)],r['box']) if ok else np.zeros(n,bool)
 lifted=len({a['id'] for a in p if a.get('lift',0)>.07})
 return dict(run=d.name,method=r['method'],n=n,lift=lifted,stable=int(stable.sum()),final=int(fin.sum()),success=int(stable.all() and lifted==n and not r.get('error')),error=r.get('error',''),mm=[a['mm'] for a in p if 'mm' in a])
