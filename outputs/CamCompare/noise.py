import numpy as np,cv2
from pathlib import Path
h=Path(__file__).resolve().parent
data=dict(np.load(h/'noise.npz'))
patches=[np.load(f)['z'][458:569,152:258]==0 for f in sorted((h.parent/'WristTest/box').glob('sample*.npz'))]
def perturb(rgb,z,key,seed,mode='both'):
 rng=np.random.default_rng(7000+seed*10+['tray','observe','servo0','servo1','servo2','retry','servo3','servo4','servo5'].index(key))
 z=z.copy()
 if mode in ('both','jitter'):
  z+=rng.normal(0,float(data['sigma']),z.shape).astype('f')
 if mode in ('both','holes'):
  if key=='tray':
   z[data['invalid'][seed%2]]=0
  else:
   r,g,b=rgb.astype('f').transpose(2,0,1)
   m=((r>1.35*g)&(r>1.35*b)&(r>65)).astype('uint8')
   cs=cv2.findContours(m,0,2)[0]
   if cs:
    x,y,w,t=cv2.boundingRect(max(cs,key=cv2.contourArea))
    mask=cv2.resize(patches[int(rng.integers(len(patches)))].astype('uint8'),(w,t),interpolation=cv2.INTER_NEAREST)
    z[y:y+t,x:x+w][mask>0]=0
 return z
