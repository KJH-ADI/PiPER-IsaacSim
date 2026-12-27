import numpy as np,json,csv
from pathlib import Path
def read(f):return list(csv.DictReader(open(f+'.csv')))
p=read('paired');s=read('summary');t=read('trials')
assert len(t)==160
for m in ['Geo','Servo','PPO','SAC']:
 rows=[r for r in t if r['method']==m]
 print(m,*(sum(int(r[k]) for r in rows) for k in ('success','lift','stable','final')))
print('failed',[(r['run'],r['error'],r['final']) for r in t if int(r['success'])==0])
rng=np.random.default_rng(601)
ids=rng.integers(0,10,(10000,10))
with open('effects.csv','w') as f:
 w=csv.writer(f);w.writerow(['condition','method','servo_minus_method_mm','layout_bootstrap_low','layout_bootstrap_high','wins','pairs'])
 for c in ['Clean','Depth','Initial','Persistent']:
  g=[r for r in p if r['condition']==c]
  for m in ['PPO','SAC']:
   diff=np.array([float(r['Servo'])-float(r[m]) for r in g])
   k=np.array([int(r['case']) for r in g])
   boot=np.bincount(k,diff,minlength=10)[ids].sum(1)/np.maximum(1,np.bincount(k,minlength=10)[ids].sum(1))
   row=[c,m,diff.mean(),*np.quantile(boot,[.025,.975]),int((diff>0).sum()),len(g)]
   w.writerow(row);print(c,m,np.round(row[2:],4))
a=json.load(open('status.json'));a.update(msg='Isaac Sim   ·   카메라 오차 비교 완료    |    160 / 160판',foot='저장 화면   ·   '+'    '.join(m+' '+str(sum(int(r['success']) for r in t if r['method']==m))+'/40' for m in ['Geo','Servo','PPO','SAC']),p=1)
Path('status.json').write_text(json.dumps(a))
