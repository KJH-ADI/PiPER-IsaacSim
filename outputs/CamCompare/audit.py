import csv,json,torch,numpy as np
from pathlib import Path
import learn
from league_score import grade
def read(p):return json.loads(Path(p).read_text())
cases,batches=read('schedule.json')
ofs=read('../Real5Sim/measure.json')
models={}
for key in ['PPO','SAC']:
 p=Path(key+'.pt')
 assert p.read_bytes()==(Path('../League')/p).read_bytes()
 pi=learn.net(3,4);pi.load_state_dict(torch.load(p,weights_only=True));models[key]=pi.eval()
M=['Geo','Servo','PPO','SAC'];C=['Clean','Depth','Initial','Persistent']
rows=[];picks={};initial={};summary=[]
def save(f,rr):
 with open(f,'w') as h:
  w=csv.DictWriter(h,list(rr[0]));w.writeheader();w.writerows(rr)
for j,(case,pair) in enumerate(batches):
 mark=Path(f'B{j:02}.json')
 if not mark.exists():break
 batch=read(mark)
 assert sorted((r['condition'],r['method']) for r in batch)==sorted((c,m) for c in pair for m in M)
 for r in batch:
  d=Path(r['run']);actual=grade(d);assert all(r[k]==v for k,v in actual.items())
  a=read(d/'result.json');m=r['method'];c=r['condition']
  assert a['method']==m and a['condition']==c and a['seed']==cases[case]['seed'] and a['slots']==cases[case]['ids'] and r['case']==case
  for k,p in enumerate(a['picks']):
   off=np.array(ofs[(a['seed']+k)%5]['delta']) if c in C[2:] else np.zeros(2)
   x=np.array(p['initial'])
   assert np.allclose(x,p['raw']-off*.001)
   if 'mm' not in p:continue
   assert len(p['updates'])==(0 if m=='Geo' else 3)
   for l,u in enumerate(p['updates']):
    dx=u['obs']-x
    res=learn.action(models[m],dx,l) if m in models else np.zeros(2)
    assert np.allclose(res,u['residual'],atol=1e-9)
    x+=dx*.65+res
    assert np.allclose(x,u['target'],atol=1e-9)
   key=(case,c,k)
   picks.setdefault(key,{})[m]=p['mm']
   initial.setdefault(key,{})[m]=(p['id'],np.array(p['truth']),np.linalg.norm(off))
  rows.append(dict(**r,seconds=a['seconds']))
save('trials.csv',rows)
paired=[]
for key,vals in sorted(picks.items()):
 if len(vals)!=4:continue
 meta=list(initial[key].values())
 assert len(set(t[0] for t in meta))==1 and max(np.linalg.norm(t[1]-meta[0][1]) for t in meta)<.001
 paired.append(dict(case=key[0],condition=key[1],pick=key[2]+1,offset_mm=meta[0][2],**{m:vals[m] for m in M}))
save('paired.csv',paired)
for c in C:
 for m in M:
  group=[r for r in rows if r['condition']==c and r['method']==m]
  if not group:continue
  b=[p for p in paired if p['condition']==c]
  avg=lambda v:round(float(np.mean(v)),4)
  diff=[p['Servo']-p[m] for p in b]
  diffs=[np.mean([p['Servo']-p[m] for p in b if p['case']==k]) for k in set(p['case'] for p in b)]
  summary.append(dict(condition=c,method=m,success=sum(r['success'] for r in group),trials=len(group),lift=sum(r['lift'] for r in group),stable=sum(r['stable'] for r in group),n=sum(r['n'] for r in group),pairs=len(b),mm=avg([p[m] for p in b]),gain_vs_servo=avg(diff),better_picks=sum(v>0 for v in diff),better_layouts=sum(v>0 for v in diffs)))
save('summary.csv',summary)
print('verified',len(rows),'paired picks',len(paired),'errors',[(r['run'],r['error']) for r in rows if r['error']])
