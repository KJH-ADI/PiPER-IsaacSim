"""Three-step residual servo MDP using recorded Isaac Sim image estimates.
True centers only define training errors, never inference features."""
from pathlib import Path
import json, numpy as np, time, copy
import torch as t
from torch import nn
from torch.distributions import Normal
H=Path(__file__).resolve().parent
N=64
B=128
def samples():
 rows=[]
 for i in range(1,10):
  d=json.loads((H/f'train{i}'/'result.json').read_text())
  a=d['picks'][0]
  assert len(a['updates'])==3 and a['count']==i
  rows.append((np.array([a['initial']]+[u['obs'] for u in a['updates']])-a['truth'])*1000)
 assert np.shape(rows)==(9,4,2)
 return t.tensor(np.asarray(rows),dtype=t.float32)
def net(d,n):
 return nn.Sequential(nn.Linear(d,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh(),nn.Linear(48,n))
def dist(pi,x):
 m,s=pi(x).chunk(2,-1)
 return Normal(m,(s-1).clamp(-4,.2).exp())
def state(z,e,i):
 return t.cat((z[:,i+1]-e,t.full_like(e[:,:1],i-1)),1)
def step(x,e,a):
 delta=x[:,:2]
 residual=(.45*delta.abs()+.12).clamp(max=1)*a
 e=e+.65*delta+residual
 return e,-5*e.norm(dim=1)-.02*residual.square().sum(1)
def action(pi,delta,i):
 x=t.tensor([[*(delta*1000),i-1]],dtype=t.float32)
 with t.no_grad(): a=t.tanh(dist(pi,x).mean)[0].numpy()
 return np.minimum(1,.45*np.abs(delta*1000)+.12)*a/1000
def env(data):
 g=t.Generator().manual_seed(4017)
 for _ in range(B):
  z=data[t.randint(len(data),(N,),generator=g)].clone()
  # random rotation of the initial difference prevents learning one fixed direction
  theta=t.rand(N,generator=g)*6.2831853
  radius=z[:,0].norm(dim=1)
  z[:,0]=t.stack((radius*theta.cos(),radius*theta.sin()),1)
  z[:,0]+=t.randn(N,2,generator=g)*.28
  yield z
def report(name,pi,data,k,start):
 with t.no_grad():
  e=data[:,0]
  for i in range(3):
   x=state(data,e,i)
   e,_=step(x,e,t.tanh(dist(pi,x).mean))
  r=dict(n=k*N*3,err=float(e.norm(dim=1).mean()),seconds=time.monotonic()-start)
 p=H/(name+'.json')
 p.with_suffix('.tmp').write_text(json.dumps(r));p.with_suffix('.tmp').replace(p)
 with open(H/(name+'.jsonl'),'a') as f:f.write(json.dumps(r)+'\n')
 if k%32==0:print(name,r,flush=True)
 if k%32==0:t.save(pi.state_dict(),H/f'{name}_{k}.pt')
def train(name,data):
 t.manual_seed(495);start=time.monotonic()
 pi=net(3,4)
 pi.load_state_dict(t.load(H.parent/'Real5Sim'/(name+'.pt'),weights_only=True))
 ppo=name=='PPO'
 if ppo:
  v=net(3,1)
  opt=t.optim.Adam([*pi.parameters(),*v.parameters()],lr=.001)
 else:
  qs=nn.ModuleList([net(5,1),net(5,1)])
  frozen=copy.deepcopy(qs).requires_grad_(False)
  opt=t.optim.Adam(pi.parameters(),lr=.0006)
  qopt=t.optim.Adam(qs.parameters(),lr=.001)
  replay=t.empty((N*B*3,10));cursor=0
  def draw(x):
   d=dist(pi,x);raw=d.rsample();a=raw.tanh()
   return a,(d.log_prob(raw)-t.log(1-a.square()+1e-6)).sum(1)
  def Q(models,x,a):
   return t.stack([m(t.cat([x,a],1)).flatten() for m in models])
 report(name,pi,data,0,start)
 for k,z in enumerate(env(data),1):
  batch=[];e=z[:,0]
  with t.no_grad():
   for i in range(3):
    x=state(z,e,i);d=dist(pi,x);u=d.sample();a=u.tanh()
    if not ppo and k<=4:a=t.rand_like(a)*2-1
    e,r=step(x,e,a)
    if ppo:batch.append((x,u,d.log_prob(u).sum(1),r,v(x).flatten()))
    else:
     nxt=state(z,e,i+1) if i<2 else t.zeros_like(x)
     replay[cursor:cursor+N]=t.cat((x,a,r[:,None],nxt,t.full_like(r[:,None],float(i<2))),1);cursor+=N
  if ppo:
   x,u,old,r,base=[t.cat(b) for b in zip(*batch)]
   returns=r.reshape(3,N).clone()
   for j in [1,0]:returns[j]+=.95*returns[j+1]
   ret=returns.flatten();adv=ret-base;adv=(adv-adv.mean())/(adv.std()+1e-6)
   for _ in range(5):
    for ids in t.randperm(len(x)).split(96):
     d=dist(pi,x[ids]);ratio=(d.log_prob(u[ids]).sum(1)-old[ids]).exp()
     loss=-t.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()+.5*(v(x[ids]).flatten()-ret[ids]).square().mean()-.002*d.entropy().mean()
     opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(pi.parameters(),.5);opt.step()
  elif k>4:
   for _ in range(16):
    x,a,r,x2,mask=replay[t.randint(cursor,(128,))].split([3,2,1,3,1],1)
    with t.no_grad():
     a2,lp=draw(x2);y=r.flatten()+.95*mask.flatten()*(Q(frozen,x2,a2).min(0).values-.035*lp)
    loss=(Q(qs,x,a)-y).square().mean()
    qopt.zero_grad();loss.backward();qopt.step()
    ac,lp=draw(x);loss=(.035*lp-Q(qs,x,ac).min(0).values).mean()
    opt.zero_grad();loss.backward();opt.step()
    with t.no_grad():
     for dst,src in zip(frozen.parameters(),qs.parameters()):dst.lerp_(src,.01)
  if k%4==0:report(name,pi,data,k,start)
 t.save(pi.state_dict(),H/(name+'.pt'))
def load():
 out={}
 for name in ('PPO','SAC'):
  prev=net(3,4);prev.load_state_dict(t.load(H.parent/'Real5Sim'/(name+'.pt'),weights_only=True));out['old'+name.lower()]=prev.eval()
  pi=net(3,4);pi.load_state_dict(t.load(H/(name+'.pt'),weights_only=True));out[name.lower()]=pi.eval()
 return out
def main():
 t.set_num_threads(1)
 data=samples()
 import sys
 assert sys.argv[1] in ('PPO','SAC')
 train(sys.argv[1],data)
if __name__=='__main__':main()
