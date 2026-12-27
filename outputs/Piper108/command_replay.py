"""No CAN. Reconstruct command schedules from the recorded real transport waypoints."""
from pathlib import Path
import sys,json, numpy as np
h=Path(__file__).resolve().parent
sys.path.insert(0,str(h/'vendor'))
import motion
out={}
for f in sorted((h.parent/'StaticCal/four').glob('?move.json')):
 way,held,step=json.loads(f.read_text())
 q=np.deg2rad(way)
 period=.135 if step>=250 else .17
 legacy=[];smooth=[]
 for i,(a,b) in enumerate(zip(q,q[1:])):
  ticks=max(abs(round(x*1000)-round(y*1000)) for x,y in zip(way[i],way[i+1]))//step+1
  legacy.extend([(a+(b-a)*j/ticks,period) for j in range(1,ticks+1)])
  legacy.append((b,1.1))
  smooth.extend([pos for pos,vel in motion.segment(a,b)])
 total=sum(t for p,t in legacy)
 new=np.array([q[0]]+smooth)
 # Resample to equal duration. Compare position command increments only.
 times=np.linspace(0,len(new)-1,round(total*120)+1)
 equal=np.stack([np.interp(times,np.arange(len(new)),v) for v in new.T],1)
 def inc(arr):return np.degrees(abs(np.diff(arr,axis=0))).max()
 out[f.stem]=dict(legacy_s=total,legacy_step_deg=inc(np.array([q[0]]+[p for p,t in legacy])),matched_time_step_deg=inc(equal),experimental_profile_step_deg=inc(new),waypoints=len(q))
print(json.dumps(out,indent=2))
(h/'command_replay.json').write_text(json.dumps(out,indent=2))
