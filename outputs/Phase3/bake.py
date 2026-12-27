from pathlib import Path
import json,numpy as np,time
from pxr import Usd,UsdGeom,UsdPhysics,Gf
from sim.mirror_kinematics import apply_recorded_pose
here=Path(__file__).resolve().parent
s=Usd.Stage.Open(str(here/'scene.usda'))
s.SetStartTimeCode(0);s.SetTimeCodesPerSecond(120);s.SetFramesPerSecond(30)
for p in s.Traverse():
 if p.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
 if p.IsA(UsdPhysics.Joint):UsdPhysics.Joint(p).CreateJointEnabledAttr(False)
xf=UsdGeom.Xformable(s.GetPrimAtPath('/World/Block'))
xf.ClearXformOpOrder()
op=xf.AddTransformOp(opSuffix='recorded')
from layout3 import apply
boxes=json.loads((here/'boxes.json').read_text())
cases=[];t=0
for d in sorted((here/'runs').iterdir()):
 for _ in range(240):
  if (d/'result.json').exists():break
  time.sleep(1)
 c=json.loads((d/'config.json').read_text())
 truth=json.loads((here.parent/'Phase1/data/truth.json').read_text())[26+c['id']]
 color=xf.GetPrim().GetAttribute('primvars:displayColor')
 for at in (t,):color.Set([Gf.Vec3f(*truth['color'])],at)
 result=json.loads((d/'result.json').read_text())
 data=json.loads((d/'trace.json').read_text())
 b=boxes[c['id']-1]
 for at in [t,t+len(data)-1]: apply(s,b,at)
 cases.append(dict(**c,**result,color_name=b['name'],t=t,n=len(data),phases={a['phase']:i for i,a in enumerate(data)}))
 print('BAKE',d.name,len(data),flush=True)
 for i in [*range(0,len(data),4),len(data)-1]:
  a=data[i]
  poses=apply_recorded_pose(s,np.array(a['q']))
  for path in poses:
   attr=s.GetPrimAtPath(path).GetAttribute('xformOp:transform:recorded')
   attr.Set(attr.Get(),t+i)
  v=a['objects'][0]
  m=Gf.Matrix4d(1).SetRotate(Gf.Quatd(v[3],Gf.Vec3d(*v[4:]))).SetTranslateOnly(Gf.Vec3d(*v[:3]))
  op.Set(Gf.Matrix4d().SetScale(truth['size'])*m,t+i)
 color.Set([Gf.Vec3f(*truth['color'])],t+len(data)-1)
 t+=len(data)
s.SetEndTimeCode(t-1)
for p in s.Traverse():
 at=p.GetAttribute('xformOp:transform:recorded')
 if at and at.GetNumTimeSamples():at.Set(at.Get(0))
s.GetRootLayer().Export(str(here/'replay.usdc'))
(here/'index.json').write_text(json.dumps(cases,indent=1))
