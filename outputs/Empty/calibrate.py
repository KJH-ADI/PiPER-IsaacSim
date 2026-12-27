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
q=np.array([-31.947,22.06,-26.015,0,44.064,0])
c=ik.fk(np.deg2rad(q))@T
d=np.load(here/'current.npz')
z=d['z'];fx,fy,cx,cy=d['K'];j,i=np.indices(z.shape)
M=c.copy()
M[:3,:3]=c[:3,:3]@d['R']
M[:3,3]+=c[:3,:3]@d['t']
X=np.stack([(i-cx)*z/fx,(j-cy)*z/fy,z],axis=-1)@M[:3,:3].T+M[:3,3]
old=get('Table').GetAttribute('xformOp:translate').Get()[2]+.02
mask=(abs(X[:,:,2]-old)<.009)&(X[:,:,0]>.21)&(X[:,:,0]<.54)&(abs(X[:,:,1])<.27)
pts=X[mask]
height=np.median(pts[:,2])
print('table',old,height,len(pts),np.percentile(pts[:,2]-height,[5,95]))
ir=cv2.imread(str(here/'current_left.png'),0)
rgb=cv2.imread(str(here/'current.png'),0)
def back(uv,image):
 K=mats[image];w=poses[image]
 a=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T@w[:3,:3].T
 return (w[:3,3]+a*((height-w[2,3])/a[:,2:]))[:,:2]
mats=[np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]),np.array([[911.16,0,657.291],[0,911.176,373.834],[0,0,1]])]
poses=[M,c]
def region(k,u,v):
 im=[ir,rgb][k]
 n,b,stats,ct=cv2.connectedComponentsWithStats((im<[25,60][k]).astype('uint8'))
 label=b[v,u]
 assert label and stats[label,4]<4000
 y,x=np.where(b==label)
 return back(np.c_[x,y],k)
names=['M276','M376','M492','M249','M375','M539','M212','M405','Mnew']
irspots=[(99,269),(182,242),(269,210),(100,364),(199,319),(307,274),(106,474),(242,412),(354,349)]
rgbspots={1:(173,377),2:(355,309),4:(215,541),5:(444,447),8:(547,600)}
def rect(a):
 (x,y),(w,h),theta=cv2.minAreaRect(np.float32(a*1000))
 if theta>45:theta-=90;w,h=h,w
 return np.array([x,y,w,h,theta])
rows=[]
for idx,name in enumerate(names):
 a=rect(region(0,*irspots[idx]))
 if idx in rgbspots:a=rect(region(1,*rgbspots[idx]))
 rows.append(a)
print(np.round(rows,2))
# The near left sticker is cut off by the IR image border.
rows[6][0]-=4.
rows[6][2:]=[18.,25.,-89.]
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
apply_recorded_pose(s,np.r_[np.deg2rad(q),0.,0.])
for idx,value in enumerate(q,1):
 UsdPhysics.DriveAPI.Get(get(f'Piper/joints/joint{idx}'),'angular').GetTargetPositionAttr().Set(float(value))
s.GetRootLayer().Export(str(here/'calibrated_with_cubes.usda'))
for key in ['Block','Cubes']:s.RemovePrim('/World/'+key)
s.GetRootLayer().Export(str(here/'empty.usda'))
upper=[0,25.976,-31.967,0,54.004,0]
apply_recorded_pose(s,np.r_[np.deg2rad(upper),0.,0.])
for idx,value in enumerate(upper,1):
 UsdPhysics.DriveAPI.Get(get(f'Piper/joints/joint{idx}'),'angular').GetTargetPositionAttr().Set(float(value))
s.GetRootLayer().Export(str(here/'empty_upper.usda'))
# Validation against a previously recorded frame, using only unobstructed markers.
def pixels(p):
 a=(np.array(p)-w[:3,3])@w[:3,:3]
 return a[:,:2]/a[:,2:]*911.16+[657.291,373.834]
w=ik.fk(np.deg2rad(upper))@T
im=cv2.imread(str(here.parent/'Views'/'upper.png'),0)
_,labels,_,ct=cv2.connectedComponentsWithStats((im<55).astype('uint8'))
ids=[1,3,5,7]
meas=np.array([ct[labels[y,x]] for x,y in [(717,155),(542,311),(929,319),(740,512)]])
errs=[np.linalg.norm(pixels(a)[ids]-meas,axis=1) for a in [oldcenters,newcenters]]
print('top separate check',errs,'mean',np.mean(errs,axis=1))
report=dict(table_change_mm=1000*offset,observations=len(pts),markers_mm_deg=np.round(rows,3).tolist(),partial_marker_index=6,upper_check_old_px=errs[0].tolist(),upper_check_new_px=errs[1].tolist())
(here/'measurement.json').write_text(json.dumps(report,indent=2))
for f in ['empty','empty_upper','calibrated_with_cubes']:
 stage=Usd.Stage.Open(str(here/(f+'.usda')))
 assert bool(stage.GetPrimAtPath('/World/Block'))==('with_cubes' in f)
 assert len(stage.GetPrimAtPath('/World/Markers').GetChildren())==10
 assert len(stage.GetPrimAtPath('/World/Box').GetChildren())==5
