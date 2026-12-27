import numpy as np,json,sys
from pathlib import Path
from estimate import infer
h=Path(__file__).resolve().parent
d=h/'data'
cam=np.load(d/'camera.npz')
rng=np.random.default_rng(1234)
out=[]
for f in sorted(d.glob('[0-9][0-9].npz')):
 p=np.load(f);z=p['z'];rgb=p['rgb']
 clean=infer(rgb,z,cam['T'],cam['K'])
 z+=rng.normal(0,.0015,z.shape).astype('f')
 z[rng.random(z.shape)<.08]=0
 noisy=infer(rgb,z,cam['T'],cam['K'])
 out.append([clean,noisy])
(h/'predictions.json').write_text(json.dumps(out,allow_nan=False))
