"""Offline timing audit of saved trajectories. No device access."""
from pathlib import Path
import json,numpy as np
h=Path(__file__).resolve().parent
r={}
for p in sorted((h.parent/'StaticCal/four').glob('?move.json')):
 q,_,s=json.loads(p.read_text())
 n=sum(max(abs(round(x*1000)-round(y*1000)) for x,y in zip(a,b))//s+1 for a,b in zip(q,q[1:]))
 r[p.stem]=dict(commands=n,feedback_seconds=round(n*(.135 if s>=250 else .17)+1.1*(len(q)-1),3))
phases=[np.load(p)['phase'] for p in (h.parent/'CamCompare').glob('B??_*_SAC/motion.npz')]
assert len(phases)==40
out=dict(real_plan_estimates=r,sim_seconds_per_pick=sum(map(len,phases))/120/80,sim_four_seconds=[len(p)/120 for p in phases if (p=='ready').sum()==264],sim_repeat_scan_nominal_seconds=(168+50+168+50)/120)
print(out)
(h/'baseline.json').write_text(json.dumps(out,indent=2))
