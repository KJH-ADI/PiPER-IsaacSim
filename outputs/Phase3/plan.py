from pathlib import Path
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import CubicSpline
from sim.sim_ik import IK
from sim.gripper_geometry import GripperGeometry
import numpy as np,json,sys
here=Path(__file__).resolve().parent
s=Usd.Stage.Open(str(here/'scene.usda'))
ik=IK(s);geom=GripperGeometry(s,ik)
def solve(case):
 xy=np.array(case['xy'])
 radial=np.degrees(np.arctan2(xy[1],xy[0]))
 yaw=case['yaw']+90*round((radial-case['yaw'])/90)
 for angle in [yaw,yaw-90 if yaw>radial else yaw+90]:
  for tilt in [-25,-30,-20,-35,-15]:
   for height in [.115,.093]:
    try:
     return candidate(case,xy,angle,tilt,height)
    except ValueError:pass
 raise ValueError('No IK')
def candidate(case,xy,angle,tilt,height):
 table=case['table'];box=case['box'];size=case['size']
 if size*1.42+.012>min(case['edges']):raise ValueError('insufficient space')
 w=min(.077,size+.027);closed=max(.002,size-.012)
 def orient(y):return R.from_euler('ZYZ',[y,tilt,90],degrees=True).as_matrix()@np.diag([1,-1,-1])
 start=np.r_[xy,height];low=np.r_[xy,table+max(.0105,size*.44)];dst=np.r_[box,height];drop=np.r_[box,case['rim']+.018+size*.51]
 target=-25. if angle< -20 else 0.
 q=ik.solve(start,np.deg2rad([0,90,-50,0,50,0]),orient(angle))
 for test,y in [(low,angle),(dst,target),(drop,target)]:
  p=ik.solve(test,q,orient(y))
  if test is low and geom.vertices(p,[w/2,-w/2])[:,2].min()-table<.002:raise ValueError()
 path=[];prev=angle
 a,b=map(np.array,case['scan'])
 for name,src,end,g0,g1,sec in [('tray_scan',a,a,0,0,.6),('cube_scan',a,b,0,0,1.4),('observe',b,b,0,0,.6),('align',b,q,0,w,2.6)]:
  n=int(max(sec*120,np.max(abs(end-src))*160))
  last=src
  for t in np.arange(1,n+1)/n:
   u=t**3*(10-15*t+6*t*t)
   pt=src+(end-src)*u
   path.append([name,pt.tolist(),g0+(g1-g0)*u,((pt-last)*120).tolist()])
   last=pt
 for phase,to,g,sec,y in [('ready',start,w,.55,angle),('approach',low,w,1.6,angle),('grasp',low,closed,.75,angle),('lift',np.r_[xy,height],closed,1.6,angle),('check',np.r_[xy,height],closed,.35,angle),('carry',dst,closed,2.8,target),('lower',drop,closed,1.,target),('open',drop,w,.65,target),('retract',dst,w,.9,target),('settle',dst,w,2.,target)]:
  n=round(sec*120)
  if np.allclose(start,to):samples=np.tile(q,(n,1))
  else:
   pp=[q];u=np.linspace(0,1,25)
   for t in u[1:]:
    a=t**3*(10-15*t+6*t*t)
    pp.append(ik.solve(start+(to-start)*a,pp[-1],orient(prev+(y-prev)*a)))
   sp=CubicSpline(u,pp,bc_type='clamped')
   n=max(n,int(np.max(abs(sp(np.linspace(0,1,160),1)))*120/1.5)+1)
   if n>720:raise ValueError()
   samples=sp(np.arange(1,n+1)/n)
  for i,pt in enumerate(samples):
   t=(i+1)/n;gap=w+(g-w)*t**3*(10-15*t+6*t*t)
   path.append([phase,pt.tolist(),gap,((pt-q)*120).tolist()]);q=pt
  start=to;prev=y;w=g
 case.update(angle=angle,tilt=tilt,height=height)
 return path
for d in sorted((here/'runs').iterdir())[int(sys.argv[1])::6]:
 c=json.loads((d/'measured.json').read_text())
 try:
  if 'error' in c:raise ValueError(c['error'])
  path=solve(c)
  (d/'path.json').write_text(json.dumps(path))
 except ValueError as e:c['error']=str(e)
 (d/'config.json').write_text(json.dumps(c))
 print(c,flush=True)
