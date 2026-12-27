import numpy as np,torch as t,json
from pathlib import Path
import learn
class Shared:
 def __init__(self,root,kind='PPO'):
  self.root=root
  t.manual_seed(9321);t.set_num_threads(1)
  self.pi=learn.net(3,4)
  self.pi.load_state_dict(t.load(root.parent/'GridMulti'/(kind+'.pt'),weights_only=True))
  self.v=learn.net(3,1)
  self.opt=t.optim.Adam([{'params':self.pi.parameters(),'lr':.00015},{'params':self.v.parameters(),'lr':.002}])
  self.roll=[[] for _ in range(9)]
  self.n=self.total=0
 @t.no_grad()
 def act(self,lane,d,i):
  x=t.tensor([[*(d*1000),i-1]],dtype=t.float32)
  dist=learn.dist(self.pi,x);raw=dist.sample()
  self.roll[lane].append((x,raw,dist.log_prob(raw).sum(1)))
  return np.minimum(1,.45*np.abs(d*1000)+.12)*raw.tanh()[0].numpy()/1000
 def update(self,rows):
  data=[];rews=[]
  for lane,a in enumerate(rows):
   if not a or len(self.roll[lane])!=3 or 'inside' not in a:continue
   ret=float(a['id'] in a['inside'])+float(a.get('lift',0)>.07)-min(a['mm'],3.)
   rews.append(ret)
   for u,(x,raw,lp) in reversed(list(zip(a['updates'],self.roll[lane]))):
    ret=.95*ret-1000*np.linalg.norm(np.subtract(u['target'],a['truth']))
    data.append((x,raw,lp,t.tensor([ret],dtype=t.float32)))
  self.roll=[[] for _ in range(9)]
  if not data:return
  x,raw,lp,returns=map(t.cat,zip(*data))
  adv=returns-self.v(x).flatten().detach();adv=(adv-adv.mean())/(adv.std()+1e-6)
  for _ in range(4):
   d=learn.dist(self.pi,x);ratio=(d.log_prob(raw).sum(1)-lp).exp()
   loss=-t.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.5*(self.v(x).flatten()-returns).square().mean()
   self.opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(self.pi.parameters(),.5);self.opt.step()
  self.n+=1;self.total+=len(data)
  t.save(self.pi.state_dict(),self.root/f'PPO{self.n}.pt')
  r=dict(update=self.n,steps=self.total,rewards=rews,loss=float(loss.detach()))
  with (self.root/'PPO.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
  print('ONLINE',r,flush=True)
class SAC(Shared):
 def __init__(self,root):
  super().__init__(root,'SAC')
  import copy
  self.q=t.nn.ModuleList([learn.net(5,1),learn.net(5,1)])
  self.target=copy.deepcopy(self.q).requires_grad_(False)
  self.opt=t.optim.Adam(self.pi.parameters(),lr=.00008)
  self.qopt=t.optim.Adam(self.q.parameters(),lr=.0015)
  self.buf=[]
 def draw(self,x):
  d=learn.dist(self.pi,x);u=d.rsample();a=u.tanh()
  return a,(d.log_prob(u)-t.log(1-a.square()+1e-6)).sum(1)
 def Q(self,nets,x,a):
  return t.stack([net(t.cat((x,a),1)).flatten() for net in nets])
 def update(self,rows):
  rews=[]
  for lane,p in enumerate(rows):
   seq=self.roll[lane]
   if not p or len(seq)!=3 or 'inside' not in p:continue
   end=float(p['id'] in p['inside'])+float(p.get('lift',0)>.07)-min(p['mm'],3.)
   rews.append(end)
   for k,(x,raw,_) in enumerate(seq):
    r=-1000*np.linalg.norm(np.subtract(p['updates'][k]['target'],p['truth']))+(.95*end if k==2 else 0.)
    self.buf.append(t.cat((x,raw.tanh(),t.tensor([[r]],dtype=t.float32),seq[k+1][0] if k<2 else t.zeros_like(x),t.tensor([[float(k<2)]])),1))
  self.roll=[[] for _ in range(9)]
  if not rews:return
  buf=t.cat(self.buf)
  for step in range(24):
   x,a,r,x2,mask=buf[t.randint(len(buf),(32,))].split([3,2,1,3,1],1)
   with t.no_grad():
    act,lp=self.draw(x2)
    y=r.flatten()+.95*mask.flatten()*(self.Q(self.target,x2,act).min(0).values-.035*lp)
   loss=(self.Q(self.q,x,a)-y).square().mean()
   self.qopt.zero_grad();loss.backward();self.qopt.step()
   if step%3==2:
    act,lp=self.draw(x)
    obj=(.035*lp-self.Q(self.q,x,act).min(0).values).mean()
    self.opt.zero_grad();obj.backward();self.opt.step()
   with t.no_grad():
    for tar,src in zip(self.target.parameters(),self.q.parameters()):tar.lerp_(src,.04)
  self.total=len(buf);self.n+=1
  t.save(self.pi.state_dict(),self.root/f'SAC{self.n}.pt')
  with (self.root/'SAC.jsonl').open('a') as f:f.write(json.dumps(dict(update=self.n,steps=self.total,rewards=rews,loss=float(loss.detach())))+'\n')
