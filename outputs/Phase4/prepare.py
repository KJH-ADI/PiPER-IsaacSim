from pathlib import Path
import numpy as np,json
src=json.load(open('../ObserveNoise/schedule.json'))
rng=np.random.default_rng(412893)
cases=[]
for j in rng.permutation(9):
 c=src[j].copy()
 c.update(xy=(np.array(c['xy'])+rng.uniform(-.004,.004,2)).tolist(),yaw=float(rng.uniform(0,90)),seed=int(40000+j))
 for m in ['geo','servo','ppo','sac']:
  cases.append(dict(c,scene=len(cases)+1,group=m,servo=m!='geo'))
Path('schedule.json').write_text(json.dumps(cases,indent=1))
