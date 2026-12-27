import random,json
rng=random.Random(59217)
cases=[]
ids=list(range(1,10));rng.shuffle(ids)
for n in [1]*5+[2,2,3,4,4]:
 slots=[ids.pop()] if n==1 else rng.sample(range(1,10),n)
 cases.append(dict(ids=slots,seed=950000+len(cases)*10+sum(len(r['ids']) for r in cases)%5))
order=[0,6,1,7,2,5,3,8,4,9]
batches=[]
for j,i in enumerate(order):
 a,b=(['Initial','Clean'],['Depth','Persistent']) if j%2==0 else (['Persistent','Depth'],['Clean','Initial'])
 for pair in [a,b]:batches.append([i,pair])
json.dump([cases,batches],open('schedule.json','x'),indent=2)
