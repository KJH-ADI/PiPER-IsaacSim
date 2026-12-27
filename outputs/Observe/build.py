import sys,json,numpy as np
from pathlib import Path
from pxr import Usd,UsdGeom,Gf
import layout
sys.path[:0]=['../Servo','../Phase3']
from sim.mirror_kinematics import apply_recorded_pose
from layout3 import apply
pairs=list(json.load(open('measurements.json')).values())
x,y,l,w,a,z=np.median([[b[k] for k in ('x','y','length','width','yaw','height')] for b,c in pairs if b],axis=0)
cx,cy,ca=np.median([[*c['center'][:2],(c['yaw']+45)%90-45] for b,c in pairs if c],axis=0)
q=[-31.917,22.026,-25.979,0,43.953,0]
cfg=dict(xy=[x/1000,y/1000],dims=[l/1000,w/1000,z/1000],angle=a,color=[.78,.91,.99])
print(cfg,cx,cy,ca)
Path('settings.json').write_text(json.dumps(dict(joints_deg=q,box=cfg,cube=[cx,cy,ca]),indent=2))
s=Usd.Stage.CreateNew('default.usda')
s.GetRootLayer().subLayerPaths=['../Workbench/default.usda']
UsdGeom.SetStageMetersPerUnit(s,1);UsdGeom.SetStageUpAxis(s,'Z');s.SetDefaultPrim(s.GetPrimAtPath('/World'))
apply(s,cfg)
s.GetPrimAtPath('/World/Markers/BoxCorner').GetAttribute('xformOp:translate').Set(Gf.Vec3d(.32184,-.18644,-.018143829))
apply_recorded_pose(s,[*np.deg2rad(q),0,0])
for i,v in enumerate(q+[0,0],1):
 name='angular' if i<7 else 'linear'
 s.GetPrimAtPath('/World/Piper/joints/joint'+str(i)).GetAttribute(f'drive:{name}:physics:targetPosition').Set(v)
s.GetPrimAtPath('/World/Table').GetAttribute('primvars:displayColor').Set([Gf.Vec3f(.135,.115,.104)])
s.GetRootLayer().Save()
s=Usd.Stage.Open('default.usda')
assert not s.GetPrimAtPath('/World/Block')
cam=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(s.GetPrimAtPath('/World/Piper/link6/WideRGB'))).T@np.diag([1,-1,-1,1])
assert np.allclose(cam,np.load('T.npy'),atol=1e-6)
layout.write([(5,'Observed','Red',25,10,ca)],'preview.usda')
