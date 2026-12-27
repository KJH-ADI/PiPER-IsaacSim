from pathlib import Path
import numpy as np,sys
from pxr import Usd,UsdGeom,UsdPhysics,Gf
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'adi_robot_learning'))
from simulation.sim_ik import IK
from simulation.mirror_kinematics import apply_recorded_pose
from simulation.gripper_geometry import GripperGeometry
s=Usd.Stage.Open(str(here.parent/'Views'/'side.usda'))
get=lambda k:s.GetPrimAtPath('/World/'+k)
ik=IK(s)
g=GripperGeometry(s,ik)
T=np.array(UsdGeom.Xformable(get('Piper/link6/WideRGB')).GetLocalTransformation()).T@np.diag([1,-1,-1,1])
import cv2,json
from scipy.optimize import least_squares
Q=json.loads((here/'poses.json').read_text())
K=np.array([[911.16,0,657.291],[0,911.176,373.834],[0,0,1]])
def cam(k):return ik.fk(np.deg2rad(Q[k]))@T
def pixels(k,xyz):
 c=cam(k);d=(xyz-c[:3,3])@c[:3,:3]@K.T
 return d[:,:2]/d[:,2:]
def back(k,uv):
 c=cam(k);r=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T@c[:3,:3].T
 return (c[:3,3]+r*((height-c[2,3])/r[:,2:]))[:,:2]
def getHeight(k):
 d=np.load(here/(k+'.npz'));z=d['z'];fx,fy,cx,cy=d['K'];j,i=np.indices(z.shape)
 c=cam(k)
 a=np.stack([(i-cx)*z/fx,(j-cy)*z/fy,z],axis=-1)@d['R'].T+d['t']
 X=a@c[:3,:3].T+c[:3,3]
 points=X[(X[:,:,0]>.23)&(X[:,:,0]<.53)&(abs(X[:,:,1])<.23)&(abs(X[:,:,2]-old)<.008)]
 return float(np.median(points[:,2])) if len(points)>10000 else None
old=get('Table').GetAttribute('xformOp:translate').Get()[2]+.02
heights={k:getHeight(k) for k in Q}
height=float(np.median([heights[k] for k in ['upper','current','angle']]))
print(heights,height)
names=['M276','M376','M492','M249','M375','M539','M212','M405','Mnew']
oldpos=np.array([get('Markers/'+n).GetAttribute('xformOp:translate').Get() for n in names[:-1]])
seed=np.vstack([oldpos,[.29,-.097,old]])
def observations(k):
 im=cv2.imread(str(here/(k+'.png')),0)
 n,b,stats,ct=cv2.connectedComponentsWithStats((im<55).astype('uint8'))
 out={}
 for idx,(u,v) in enumerate(pixels(k,seed)):
  if 0<=u<1280 and 0<=v<720:
   label=b[int(v),int(u)]
   x,y,w,h,area=stats[label]
   if not label or x<2 or y<2 or x+w>=1278 or y+h>=718 or area<380 or area>8000:continue
   yy,xx=np.where(b==label)
   out[idx]=(ct[label],back(k,np.c_[xx,yy]))
 return out
obs={k:observations(k) for k in Q}
print({k:list(a) for k,a in obs.items()})
rows=[]
for idx in range(9):
 a=obs['upper'][idx][1]
 (_, _),(l,b),ang=cv2.minAreaRect(np.float32(a*1000))
 keys=[k for k in ['upper','angle','current'] if idx in obs[k]]
 def err(xy):return np.concatenate([pixels(k,np.array([[*xy,height]]))[0]-obs[k][idx][0] for k in keys])
 xy=least_squares(err,a.mean(0),loss='soft_l1',f_scale=2).x
 rows.append([*(xy*1000),l,b,ang])
newpos=np.c_[np.array(rows)[:,:2]/1000,np.full(9,height)]
from scipy.spatial.transform import Rotation
orig=T.copy()
fitkeys=['upper','angle','current','front']
FK={k:ik.fk(np.deg2rad(Q[k])) for k in Q}
def update(a):
 T[:3,:3]=orig[:3,:3]@Rotation.from_rotvec(a[:3]).as_matrix()
 T[:3,3]=orig[:3,3]+a[3:6]
 newpos[:,:2]=a[6:].reshape(9,2)
def loss(a):
 update(a)
 terms=[a[:3]/.0015,a[3:6]/.00035]
 for k in fitkeys:
  w=FK[k]@T
  ids=list(obs[k])
  p=(newpos[ids]-w[:3,3])@w[:3,:3]@K.T
  terms.append((p[:,:2]/p[:,2:]-np.array([obs[k][i][0] for i in ids])).ravel())
 return np.concatenate(terms)
sol=least_squares(loss,np.r_[np.zeros(6),newpos[:,:2].ravel()],loss='soft_l1')
update(sol.x)
print('adjust',sol.x[:6])
for idx,r in enumerate(rows):r[:2]=newpos[idx,:2]*1000
report={}
for k in obs:
 ids=[i for i in obs[k] if i<8]
 if not ids:continue
 target=np.array([obs[k][i][0] for i in ids])
 T[:]=orig
 before=pixels(k,oldpos[ids])
 update(sol.x)
 e=[np.linalg.norm(v-target,axis=1) for v in [before,pixels(k,newpos[ids])]]
 print(k,len(ids),np.mean(e,axis=1),np.max(e[1]))
 report[k]=dict(ids=ids,old=e[0].tolist(),new=e[1].tolist())
offset=height-old
for obj in [get('Table'),get('Clamp0'),get('Clamp1'),*get('Box').GetChildren(),get('Markers/BoxCorner'),get('Block'),*get('Cubes').GetChildren()]:
 a=obj.GetAttribute('xformOp:translate')
 a.Set(a.Get()+Gf.Vec3d(0,0,float(offset)))
get('Plate').GetAttribute('xformOp:translate').Set(Gf.Vec3d(0,0,height/2))
get('Plate').GetAttribute('xformOp:scale').Set(Gf.Vec3d(.185,.19,-height))
oldcenters=[];newcenters=[]
for idx,(name,(x,y,l,b,ang)) in enumerate(zip(names,rows)):
 if name=='Mnew':
  m=UsdGeom.Cube.Define(s,'/World/Markers/Mnew')
  m.CreateSizeAttr(1.)
  m.CreateDisplayColorAttr([Gf.Vec3f(.004)])
  tr=m.AddTranslateOp();scale=m.AddScaleOp()
 else:
  m=UsdGeom.Cube(get('Markers/'+name))
  tr,scale=m.GetOrderedXformOps()
  oldcenters.append(list(tr.Get()))
 rz=m.AddRotateZOp();rz.Set(float(ang))
 m.SetXformOpOrder([tr,rz,scale])
 pos=Gf.Vec3d(x/1000,y/1000,height+.000025)
 tr.Set(pos);scale.Set(Gf.Vec3d(l/1000,b/1000,.00004))
 newcenters.append(list(pos))
for camera in ['WristRGB','WideRGB','RightView']:
 at=get('Piper/link6/'+camera).GetAttribute('xformOp:transform')
 at.Set(Gf.Matrix4d((T@np.linalg.inv(orig)@np.array(at.Get()).T).T.tolist()))
s.GetRootLayer().Export(str(here/'calibrated_with_cubes.usda'))
for k in ['Block','Cubes']:s.RemovePrim('/World/'+k)
for key,q in Q.items():
 apply_recorded_pose(s,np.r_[np.deg2rad(q),0.,0.])
 for idx,value in enumerate(q,1):
  UsdPhysics.DriveAPI.Get(get(f'Piper/joints/joint{idx}'),'angular').GetTargetPositionAttr().Set(float(value))
 path=here/('empty_'+key+'.usda')
 s.GetRootLayer().Export(str(path))
 scene=Usd.Stage.Open(str(path))
 assert not scene.GetPrimAtPath('/World/Block') and not scene.GetPrimAtPath('/World/Cubes')
 assert len(scene.GetPrimAtPath('/World/Markers').GetChildren())==10
 if key=='home':s.GetRootLayer().Export(str(here/'empty.usda'))
print('checks', [np.mean([v for k in ['cross','low','tilt'] for v in report[k][a]]) for a in ['old','new']])
(here/'measurement.json').write_text(json.dumps(dict(fit=fitkeys,marker_check_px=report,table_m=height,measured_table_m=heights,markers_mm_deg=rows,view_adjust_rad_m=sol.x[:6].tolist()),indent=2))
