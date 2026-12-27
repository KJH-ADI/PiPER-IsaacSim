"""Simulation objects only. Author additions over an unmodified home-pose scene."""
from pathlib import Path
from datetime import datetime
from pxr import Sdf,Usd,UsdGeom,UsdPhysics,UsdShade,Gf
import math
here=Path(__file__).resolve().parent
base=here/'default.usda'
markers=['M276','M376','M492','M249','M375','M539','M212','M405','Mnew']
colors={"Red":(.75,.025,.027),'Orange':(.66,.101,.032),'Blue':(.01,.18,.56),'Green':(.04,.47,.1),'Yellow':(.84,.9,.01)}
source=Usd.Stage.Open(str(here.parent/'V1.0/Scenes/calibrated_with_cubes.usda'))
slots=[5,9,3,7,1]
def path(i):
 return '/World/Block' if i==0 else '/World/Cubes/Cube'+str(i+1)
def pos(stage,k):
 return stage.GetPrimAtPath('/World/'+k).GetAttribute('xformOp:translate').Get()
def add(stage,item):
 slot,shape,color,mm,grams,yaw=item
 if slot not in range(1,10) or not 10<=mm<=45 or not 1<=grams<=200 or not -180<=yaw<=180: raise ValueError('Check position, size, mass or angle')
 where=path(slots.index(slot) if slot in slots else 5+[2,4,6,8].index(slot))
 if stage.GetPrimAtPath(where):raise ValueError('Position occupied')
 if where!='/World/Block' and not stage.GetPrimAtPath('/World/Cubes'):UsdGeom.Scope.Define(stage,'/World/Cubes')
 layer=stage.GetEditTarget().GetLayer()
 if shape=='Measured':
  Sdf.CreatePrimInLayer(layer,Sdf.Path(where).GetParentPath())
  if not Sdf.CopySpec(source.GetRootLayer(),where,layer,where):raise ValueError("Cannot load preset")
  return where
 xyz=pos(stage,'Markers/'+markers[slot-1])
 if shape=="Observed":
  import json
  xyz=json.loads((here/"settings.json").read_text())["cube"];shape="Cube"
 table=pos(stage,'Table')[2]+stage.GetPrimAtPath('/World/Table').GetAttribute('xformOp:scale').Get()[2]/2
 side=mm*.001
 if shape=='Cube':
  obj=UsdGeom.Cube.Define(stage,where);obj.CreateSizeAttr(side)
 elif shape=='Cylinder':
  obj=UsdGeom.Cylinder.Define(stage,where);obj.CreateRadiusAttr(side/2);obj.CreateHeightAttr(side);obj.CreateAxisAttr('Z')
 elif shape=='Sphere':
  obj=UsdGeom.Sphere.Define(stage,where);obj.CreateRadiusAttr(side/2)
 else:raise ValueError(shape)
 obj.AddTranslateOp().Set(Gf.Vec3d(xyz[0],xyz[1],table+side/2))
 obj.AddRotateZOp().Set(float(yaw))
 obj.CreateDisplayColorAttr([Gf.Vec3f(*colors[color])])
 prim=obj.GetPrim()
 UsdPhysics.CollisionAPI.Apply(prim)
 UsdPhysics.RigidBodyAPI.Apply(prim)
 UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(grams/1000)
 material=UsdShade.Material.Get(stage,'/World/ContactMaterial')
 UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,materialPurpose='physics')
 return where
preset=[(i,'Measured','Orange',25,10,0) for i in slots]
def write(items,filename=None):
 filename=filename or datetime.now().strftime('layout_%Y%m%d_%H%M%S_%f.usda')
 target=here/'layouts'/filename
 if target.exists():raise FileExistsError(target)
 stage=Usd.Stage.CreateNew(str(target))
 stage.GetRootLayer().subLayerPaths=['../default.usda']
 UsdGeom.SetStageMetersPerUnit(stage,1)
 UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
 stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
 for item in items:add(stage,item)
 stage.GetRootLayer().Save()
 return target
if __name__=='__main__':
 for key,items in [('center',preset[:1]),('five',preset),('mixed',[(5,'Cube','Orange',25,10,0),(1,'Sphere','Blue',30,12,0),(9,'Cylinder','Green',35,20,30)])]:
  print(write(items,key+'.usda'))
