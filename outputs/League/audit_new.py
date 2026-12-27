from pathlib import Path
import json,csv,hashlib,numpy as np,torch
import learn
from league_score import grade
def read(p):return json.loads(Path(p).read_text())
s=read('split.json')
assert not set(e['seed'] for e in s['train'])&set(e['seed'] for e in s['test'])
pi={}
for m in ['PPO','SAC']:
 last=torch.load('../GridMulti/'+m+'.pt',weights_only=True)
 for k in range(1,10):
  f=Path(m+str(k)+'.pt')
  if not f.exists():break
  w=torch.load(f,weights_only=True)
  assert all(torch.isfinite(v).all() for v in w.values()) and any(not torch.equal(w[t],last[t]) for t in w)
  last=w
 if Path(m+'.pt').exists():
  w=torch.load(m+'.pt',weights_only=True)
  assert all(torch.equal(w[t],last[t]) for t in w)
  pi[m]=learn.net(3,4);pi[m].load_state_dict(w)
def action(m,d,k):
 a,b=[learn.action(pi[key],d,k) for key in ['PPO','SAC']]
 if m=='PPO':return a
 if m=='SAC':return b
 return (a+b)*.5*min(1.,.00025/max(1e-8,np.linalg.norm(a-b)))
rows=[]
for key in ['T','E']:
 for file in sorted(Path().glob(key+'??.json')):
  mark=read(file)
  assert len(mark)==(8 if key=='T' else 9)
  for row in mark:
   path=Path(row['run']);r=read(path/'result.json')
   m=row['method'];seq=int(file.stem[1:])*(4 if key=='T' else 3)+int(path.name.split('_')[1])
   case=s['train' if key=='T' else 'test'][seq]
   assert (r['seed'],r['slots'])==(case['seed'],case['ids'])
   assert grade(path)==row
   assert len(set(r['slots']))==row['n']
   for p in r['picks']:
    x=np.array(p['initial'])
    for j,u in enumerate(p['updates']):
     d=u['obs']-x;a=np.array(u['residual'])
     if key=='E':assert np.allclose(action(m,d,j),a,atol=1e-8)
     x+=.65*d+a
     assert np.allclose(x,u['target'])
   if key=='E':rows.append(dict(seq=seq,**row))
for r in rows:
 match=[q for q in rows if q['seq']==r['seq']]
 assert len(match)==3 and {q['method'] for q in match}=={'PPO','SAC','Mix'}
if rows:
 with open('validation.csv','w') as f:
  w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
stats=[]
for m in ('PPO','SAC','Mix'):
 rr=sorted([r for r in rows if r['method']==m],key=lambda r:r['seq'])
 if not rr:continue
 data=dict(method=m,scenes=len(rr),success=sum(r['success'] for r in rr),stable=sum(r['stable'] for r in rr),n=sum(r['n'] for r in rr),lift=sum(r['lift'] for r in rr),mm=np.mean([v for r in rr for v in r['mm']]),by_n=[sum(r['success'] for r in rr if r['n']==i) for i in range(1,10)])
 stats.append(data);print(data)
stats.sort(key=lambda a:(-a['success'],-a['stable'],a['mm']))
if len(rows)==162:
 assert all(r['n']==270 and r['scenes']==54 for r in stats)
 Path('rank.json').write_text(json.dumps(stats,indent=2))
 print('VERIFIED',len(rows),stats[0]['method'])
else:print('partial',len(rows))
