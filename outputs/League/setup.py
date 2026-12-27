from pathlib import Path
import random,json
rng=random.Random(568374)
seen=set()
def item(n):
 for _ in range(100):
  ids=rng.sample(range(1,10),n)
  if tuple(sorted(ids)) not in seen or n==9:break
 seen.add(tuple(sorted(ids)))
 return dict(ids=ids,seed=rng.randrange(100000,900000))
train=[]
for _ in range(4):
 ns=list(range(1,10));rng.shuffle(ns)
 train.extend(map(item,ns))
test=[]
for _ in range(2):
 ns=list(range(1,10));rng.shuffle(ns)
 for n in ns:test.extend(item(n) for j in range(3))
json.dump(dict(train=train,test=test),open('split.json','x'))
