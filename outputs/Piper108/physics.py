import os,sys
from pathlib import Path
here=Path(__file__).resolve().parent
from runner import getlock
lock=getlock()
if not lock:raise RuntimeError('busy')
from isaacsim.simulation_app import AppFramework
kit=os.environ['CARB_APP_PATH']
app=AppFramework(argv=['--no-window','--portable-root',str(here/'kit'), '--/app/enableTelemetry=false','--ext-folder',kit+'/../extscache','--ext-folder',kit+'/../exts','--enable','omni.physx','--enable','omni.physics.tensors','--enable','omni.physx.tensors'])
from pxr import Usd,UsdUtils,UsdPhysics,PhysxSchema,UsdShade,UsdGeom,Gf
import omni.physx,omni.physics.tensors as tensors,numpy as np
stage=Usd.Stage.CreateInMemory()
UsdGeom.SetStageMetersPerUnit(stage,1.0)
UsdGeom.SetStageUpAxis(stage,"Z")
UsdGeom.Xform.Define(stage,"/World")
stage.DefinePrim('/World/Physics').GetReferences().AddReference(str(here/'scene.usda'),'/World/Physics')
roots=['/World/env_0']
for i,r in enumerate(roots):
 p=UsdGeom.Xform.Define(stage,r);p.GetPrim().GetReferences().AddReference(str(here/'scene.usda'))
 p.AddTranslateOp().Set((i*6.,0.,0.))
 stage.OverridePrim(r+'/Physics').SetActive(False)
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
surface_api=material('Variable',['Block'+str(i) for i in range(9)])
surface_api.GetStaticFrictionAttr().Set(.75);surface_api.GetDynamicFrictionAttr().Set(.675)
api=PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/World/Physics'))
api.CreateEnableGPUDynamicsAttr(False);api.CreateBroadphaseTypeAttr('mbp')
sid=UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
sim=omni.physx.get_physx_simulation_interface()
sim.attach_stage(sid)
def step(i):
 sim.simulate(1/120,i/120);sim.fetch_results()
step(0)
sv=tensors.create_simulation_view('numpy')
a=sv.create_articulation_view('/World/env_*/Piper/arm_base')
b=sv.create_rigid_body_view('/World/env_*/Block*')
print('VIEWS',a.count,b.count,a.prim_paths,a.shared_metatype.dof_names,b.prim_paths[:3],flush=True)
