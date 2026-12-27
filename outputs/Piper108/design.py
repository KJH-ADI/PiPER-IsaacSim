import numpy as np,csv,json,glob,random
a=np.array([r[:8] for r in csv.reader(open('../StaticCal/hover.csv')) if len(r)>=8],float)
bias=[]
for f in sorted(glob.glob('../StaticCal/four/?move.json')):
 q=np.array(json.load(open(f))[0][-1]);r=a[:,2:]-q;v=r[np.max(abs(r),axis=1)<.15];bias.append(np.median(v,axis=0).tolist())
rng=random.Random(508027)
s=[]
for n in range(1,10):
 for j in range(12):
  s.append(dict(ids=rng.sample(range(1,10),n),angles=[rng.uniform(-45,45) for _ in range(n)],shift=[rng.uniform(-.02,.02) for _ in range(2)],seed=rng.randrange(20000000),bias=bias[j%4],ticks=[1,3,5][j%3],tau=[.02,.04,.06][j%3]))
rng.shuffle(s)
assert len(set(r['seed'] for r in s))==108
json.dump(s,open('schedule.json','w'),indent=1)
print([len(t['ids']) for t in s[:12]])
