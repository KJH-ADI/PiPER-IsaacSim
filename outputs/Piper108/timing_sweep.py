"""Offline timing sensitivity on saved targets. No controller imports."""
from pathlib import Path
import csv,torch as t,numpy as np
h=Path(__file__).resolve().parent
device='cuda' if t.cuda.is_available() else 'cpu'
rates=[1000/120,1000/60,1000/30,50.,135.,170.]
lags=[0.,10.,25.,50.,100.]
jitter=[0.,2.,5.,10.]
variants=t.cartesian_prod(t.tensor(rates,dtype=t.float64),t.tensor(lags,dtype=t.float64),t.tensor(jitter,dtype=t.float64))
period,lag,jit=variants.to(device).T[:,:,None]
g=t.Generator(device=device).manual_seed(358)
rows=[]
runs=sorted((h.parent/'CamCompare').glob('B??_*_SAC/motion.npz'))
for f in runs:
 data=np.load(f)
 q=t.tensor(data['target'],device=device,dtype=t.float32)
 # The last time-stamped target received before the current control tick.
 times=t.arange(len(q),dtype=t.float64,device=device)[None,:]*(1000/120)
 stamps=t.arange(len(q),dtype=t.float64,device=device)[None,:]*period
 arrival=stamps+lag+jit*t.rand(stamps.shape,device=device,generator=g)
 last=arrival.cummax(1).values
 idx=(t.searchsorted(last,times.expand_as(last).contiguous(),right=True)-1).clamp(min=0)
 ix=(stamps.gather(1,idx)*.12+1e-4).floor().long().clamp(max=len(q)-1)
 hold=q[ix]
 rms=((hold-q)**2).mean((1,2)).sqrt().rad2deg()
 jumps=hold.diff(dim=1).abs().flatten(1).amax(1).rad2deg()
 vals=t.stack((rms,jumps),1).cpu().numpy()
 for spec,v in zip(variants.tolist(),vals):rows.append([f.parent.name,*spec,*v])
 del hold,arrival,idx,ix,last
with open(h/'timing.csv','w') as fp:
 w=csv.writer(fp);w.writerow(['run','period_ms','delay_ms','jitter_ms','command_rms_deg','max_increment_deg']);w.writerows(rows)
print(device,t.cuda.get_device_name(0) if device=='cuda' else '',len(rows),len(runs))
for v in rates:
 a=[r[-2:] for r in rows if r[0].startswith('B') and abs(v-r[1])<.01 and r[2:4]==[25.,5.]]
 print(round(v,2),np.median(a,axis=0))
