"""Simulation only. Pose and angular limits below are experimental, not hardware settings."""
import numpy as np
from scipy.interpolate import BPoly
from ruckig import Ruckig, InputParameter, Trajectory, Result, Synchronization, DurationDiscretization
hz=120
def segment(a,b,mode):
 inp=InputParameter(6)
 inp.current_position=list(a);inp.target_position=list(b)
 inp.max_velocity=[1.5]*6;inp.max_acceleration=[3.0]*6;inp.max_jerk=[12.]*6
 if mode in ('Flow','SoftReturn'):
  inp.max_velocity=[1.28]*6;inp.max_acceleration=[2.3]*6;inp.max_jerk=[6.]*6
 inp.synchronization=Synchronization.Phase
 inp.duration_discretization=DurationDiscretization.Discrete
 tr=Trajectory(6)
 rc=Ruckig(6,1/hz).calculate(inp,tr)
 if rc not in (Result.Working,Result.Finished):raise ValueError(str(rc))
 return [tr.at_time(min(tr.duration,j/hz))[:2] for j in range(1,round(tr.duration*hz)+1)]
def modify(path,u,mode):
 if mode in ('Ruckig','Combo','Flow'):
  end=next(i for i,p in enumerate(path) if p[0]=='ready')
  seq=segment(u,path[end-1][1],mode)
  if len(seq)<end:
   new=[]
   for i,(q,v) in enumerate(seq):
    t=(i+1)/len(seq)
    new.append(['align',q,path[end-1][2]*t**3*(10-15*t+6*t*t),v])
   path=new+path[end:]
 if mode not in ('Blend','Combo','Flow','SoftReturn'):return path
 path=[p for p in path if p[0]!='ready']
 for phase,width in [('approach',48),('lower',35)]:
  k=next(j for j,p in enumerate(path) if p[0]==phase)
  lo=k-width;hi=k+width
  def state(j):
   vel=lambda i:np.array(path[i][3])
   return [np.array(path[j][1]),vel(j),(vel(j+1)-vel(j-1))*hz/2]
  poly=BPoly.from_derivatives([lo/hz,hi/hz],[state(lo),state(hi)])
  for i in range(lo+1,hi):
   path[i][1]=poly(i/hz).tolist()
   path[i][3]=poly(i/hz,nu=1).tolist()
 return path
