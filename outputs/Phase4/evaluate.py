import csv,json,math
from pathlib import Path
import numpy as np
from sim.sim_ik import IK
from pxr import Usd
ik=IK(Usd.Stage.Open('scene.usda'))
cases=json.load(open('schedule.json'))
rows=[]
for c in cases:
 d=Path('trials')/('%02d_1'%c['scene'])
 if not (d/'result.json').exists():continue
 r=json.loads((d/'result.json').read_text());t=json.loads((d/'trace.json').read_text())
 assert r['group']==c['group']
 stable=all(a['phase'].endswith('settle') and a['margin']>0 and abs(a['bottom']+.015168829)<.003 and a['top']<c['box']['dims'][2]-.018168829 and a['speed']<.01 and a['spin']<.15 for a in t[-120:])
 lifted=any(a['phase'].endswith('check') and a['bottom']+.018168829>.07 for a in t)
 assert (stable and lifted)==r['success']
 row=dict(id=c['scene'],slot=c['slot'],yaw=c['yaw'],method=c['group'],success=int(r['success']),retry=int('retry' in r),lift=int(lifted),drop=int(any(a['phase'].endswith('carry') and a['bottom']<.01 for a in t)),seconds=len(t)/120,error=r.get('error',''))
 low=[a for a in t if a['phase']=='approach']
 updates=[a for a in r['updates'] if 'target' in a and a['tick']<r['attempts'][0]['tick']]
 if low:
  m=ik.fk(low[-1]['q'][:6]);tip=(m[:3,3]+.13503*m[:3,2])[:2]
  xy=r['initial']['xy'];aim=updates[-1]['target'] if updates else xy
  goal=t[311]['objects'][0][:2]
  dist=lambda p:1000*math.dist(p,goal)
  row.update(initial_mm=dist(xy),target_mm=dist(aim),tcp_mm=dist(tip),final_mm=1000*math.dist(t[-1]['objects'][0][:2],c['box']['xy']) if r['success'] else None,updates=len(updates),max_residual_mm=max([max(map(abs,u.get('residual',[0]))) for u in updates]+[0])*1000)
  assert row['max_residual_mm']<=1.0001
 rows.append(row)
print('total',len(rows))
for k in ['geo','servo','ppo','sac']:
 g=[r for r in rows if r['method']==k]
 if g:print(k,len(g),sum(r['success'] for r in g),{v:round(float(np.mean([r[v] for r in g if r.get(v)!=None])),4) for v in ['target_mm','tcp_mm','final_mm','seconds','retry','drop']})
if len(rows)==36:
 with open('results.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(max(rows,key=len)));w.writeheader();w.writerows(rows)
