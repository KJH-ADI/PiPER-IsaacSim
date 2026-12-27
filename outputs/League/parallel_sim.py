"""Simulation only, measured rigid body motion and placement."""
import sys,json,itertools,traceback
from pathlib import Path
here=Path(__file__).resolve().parent
from runner import getlock
slot=getlock()
if not slot: raise SystemExit('simulation busy')
sys.argv=[sys.argv[0],"--portable-root",str(here.parent.parent/'work/servo-kit'),"--/app/enableTelemetry=false","--/isaac/startup/ros_bridge_extension="]
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,multi_gpu=False,limit_cpu_threads=6))
import omni.usd,numpy as np
from scipy.spatial.transform import Rotation as R
from isaacsim.core.api import World
from isaacsim.core.api.robots import Robot
from isaacsim.core.prims import SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction

omni.usd.get_context().new_stage()
for _ in range(35):app.update()
from pxr import UsdShade,UsdPhysics,PhysxSchema,Sdf
stage=omni.usd.get_context().get_stage()

import torch,os,time
from isaaclab import cloner
from pxr import UsdGeom
N=9
roots=[f'/World/env_{i}' for i in range(N)]
origin=cloner.grid_transforms(N,spacing=6.)[0]
origin-=origin[0].clone()
origins=origin.numpy()
UsdGeom.SetStageMetersPerUnit(stage,1.0)
UsdGeom.SetStageUpAxis(stage,"Z")
UsdGeom.Xform.Define(stage,"/World")
for key in ("Physics","Light","Key"):stage.DefinePrim("/World/"+key).GetReferences().AddReference(str(here/"scene.usda"),"/World/"+key)
proto=UsdGeom.Xform.Define(stage,roots[0]).GetPrim()
proto.GetReferences().AddReference(str(here/'scene.usda'))
for child in ('Physics','Light','Key'):stage.OverridePrim(roots[0]+'/'+child).SetActive(False)
src,dst,mask=cloner.make_clone_plan([[roots[0]]],['/World/env_{}'],N,cloner.sequential)
cloner.usd_replicate(stage,src,dst,torch.arange(N),mask,positions=origin)
for p in list(stage.GetPrimAtPath('/World').GetChildren()):
 if str(p.GetPath()) not in roots and p.GetName() not in ('Physics','Light','Key'):p.SetActive(False)
print('LAB CLONES',origins,flush=True)
def material(name,objects):
 mat=UsdShade.Material.Define(stage,'/World/'+name)
 api=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
 api.CreateRestitutionAttr(0.)
 api.CreateStaticFrictionAttr(1.2);api.CreateDynamicFrictionAttr(1.08)
 PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr("min")
 for key in [r+'/'+o for r in roots for o in objects]:
  prim=stage.GetPrimAtPath(key)
  UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,UsdShade.Tokens.strongerThanDescendants,'physics')
 return api
material('Pads',['Piper/link7','Piper/link8'])
for i in (7,8):
 mesh=stage.GetPrimAtPath(roots[0]+f'/Piper/link{i}/collisions/link{i}/node_STL_BINARY_')
 if mesh:print('PAD',UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial('physics')[0])
surface_api=material('Variable',['Block'+str(i) for i in range(9)])
world=World(stage_units_in_meters=1,physics_dt=1/120,rendering_dt=1/120)

arms=[world.scene.add(Robot(prim_path=r+'/Piper',name='arm'+str(i))) for i,r in enumerate(roots)]
groups=[[world.scene.add(SingleRigidPrim(prim_path=r+'/Block'+str(j),name=f'b{i}_{j}')) for j in range(9)] for i,r in enumerate(roots)]
import omni.replicator.core as rep,os,cv2,time
sys.path[:0]=[str(here),str(here.parent/'Phase1')]
from simulation.vision import attach
from pxr import UsdGeom
cam=roots[0]+"/Piper/link6/WideRGB"
from vision import detect,infer
import plan
base=np.array(UsdGeom.Xformable(stage.GetPrimAtPath(cam)).GetLocalTransformation()).T
nom=base@np.diag([1,-1,-1,1])
K=[911.16,911.176,657.291,373.834]

def camera(p,res):
 rp=rep.create.render_product(p,res)
 return [attach(rp,k) for k in ('rgb','distance_to_image_plane')]
sensors=[camera(r+'/Piper/link6/WideRGB',(1280,720)) for r in roots]
views=[attach(rep.create.render_product(r+'/Overview',(640,360)),"rgb") for r in roots[:3]]
view=views[0]
surface_api.GetStaticFrictionAttr().Set(.75);surface_api.GetDynamicFrictionAttr().Set(.675)
world.reset()
for _ in range(12):world.render()
print('SENSORS',view.get_data().shape,[a.get_data().shape for a,b in sensors],flush=True)

import random
def render(n):
 global rendered
 for _ in range(max(n-rendered,0)):world.render()
 rendered=max(n,rendered)
from free import vacancy
exec((here/'livecore.py').read_text())
for _ in range(600):
 if (here/'go').exists():
  (here/'go').unlink()
  try:
   exec((here/'experiment.py').read_text())
   break
  except Exception:traceback.print_exc()
 time.sleep(1)
app.close()
