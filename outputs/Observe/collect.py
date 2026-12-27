from fit import *
from estimate import infer
samples={}
while len(samples)<20:
 with np.load(h/'now.npz') as d:
  n=int(d['frame']);assert time.time()-d['t']<4
  if n in samples:time.sleep(.1);continue
  rgb,z,K=d['rgb'],d['z'],d['K']
 box=run(rgb,z,K)[2]
 zz=z.copy();zz[(rgb[:,:,2]>rgb[:,:,0]*1.25)&(rgb[:,:,2]>60)]=0
 cube=infer(rgb,zz,T,K)[3]
 samples[n]=[box,cube]
print(len(samples),sum(bool(b) for b,c in samples.values()),sum(bool(c) for b,c in samples.values()))
Path('measurements.json').write_text(json.dumps(samples))
cv2.imwrite('real.png',rgb[:,:,::-1])
