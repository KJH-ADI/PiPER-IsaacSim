"""Simulation only, measured rigid body motion and placement."""
import sys,json,itertools,traceback
from pathlib import Path
here=Path(__file__).resolve().parent
from runner import getlock
slot=getlock()
if not slot: raise SystemExit('simulation busy')
sys.argv=[sys.argv[0],"--portable-root",str(here.parent.parent/'work/p3-kit'),"--/app/enableTelemetry=false","--/isaac/startup/ros_bridge_extension="]
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,multi_gpu=False,limit_cpu_threads=6))
import omni.usd,numpy as np
from scipy.spatial.transform import Rotation as R
from isaacsim.core.api import World
from isaacsim.core.api.robots import Robot
from isaacsim.core.prims import SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction

omni.usd.get_context().open_stage(str(here/'scene.usda'))
for _ in range(35):app.update()
world=World(stage_units_in_meters=1,physics_dt=1/120,rendering_dt=1/120)
arm=world.scene.add(Robot(prim_path='/World/Piper',name='robot'))
cube=world.scene.add(SingleRigidPrim(prim_path='/World/Block',name='cube'))
cubes=[cube]
def trial(out):
 cfg=json.loads((out/'config.json').read_text())
 if 'error' in cfg:
  (out/'result.json').write_text(json.dumps({'success':False,'error':cfg['error']}))
  return
 path=json.loads((out/'path.json').read_text())
 truth=json.loads((here.parent/'Phase1/data/truth.json').read_text())[26+cfg['id']]
 half=truth['size']/2
 surface=truth['center'][2]-half
 b=json.loads((here/'boxes.json').read_text())[cfg['id']-1]
 cfg.update(floor=surface+.003,rim=surface+b['dims'][2],inner=np.subtract(b['dims'][:2],.006))

 offset=np.array(list(itertools.product([-half,half],repeat=3)))
 rot=R.from_euler('z',b['angle'],degrees=True).as_matrix()
 result={'success':False,'lift_m':0.,'stable_ticks':0}
 history=[]
 try:
  world.stop()
  sys.path.insert(0,str(here))
  from layout3 import apply
  apply(omni.usd.get_context().get_stage(),b)
  block=omni.usd.get_context().get_stage().GetPrimAtPath('/World/Block')
  from pxr import Gf
  block.GetAttribute('xformOp:scale').Set(Gf.Vec3f(truth['size']))
  block.GetAttribute('primvars:displayColor').Set([Gf.Vec3f(*truth['color'])])
  world.reset()
  idx=[arm.dof_names.index('joint'+str(j)) for j in range(1,9)]
  def cmd(q,w,v):
   a=np.zeros(8);b=np.zeros(8);a[idx]=[*q,w/2,-w/2];b[idx[:6]]=v
   arm.apply_action(ArticulationAction(joint_positions=a,joint_velocities=b))
   return a
  arm.set_joint_positions(cmd(*path[0][1:]))

  arm.set_joint_velocities(np.zeros(8))
  cube.set_world_pose(position=np.array(truth['center']),orientation=R.from_euler('z',truth['yaw'],degrees=True).as_quat()[[3,0,1,2]])
  cube.set_linear_velocity(np.zeros(3));cube.set_angular_velocity(np.zeros(3))
  phase=None;anchor=None;stable=0
  for i,(name,q,w,v) in enumerate(path):
   if name in ('carry','lower') and gap<cfg['size']-.006:raise ValueError('empty gripper')
   cmd(q,w,v);world.step(render=False)
   actual=arm.get_joint_positions()[idx]
   poses=np.array([np.concatenate(cube.get_world_pose()) for cube in cubes])
   p=poses[0,:3];gap=actual[6]-actual[7]
   assert np.isfinite(poses).all() and np.isfinite(actual).all()
   corners=offset@R.from_quat(poses[0,[4,5,6,3]]).as_matrix().T+p
   local=(corners[:,:2]-np.array(b['xy']))@rot[:2,:2]
   margin=float((np.array(cfg['inner'])/2-np.abs(local)).min())
   z=float(corners[:,2].min())
   speed=float(np.linalg.norm(cubes[0].get_linear_velocity()))
   spin=float(np.linalg.norm(cubes[0].get_angular_velocity()))
   history.append(dict(phase=name,q=actual.tolist(),objects=poses.tolist(),speed=speed,spin=spin,gap=float(gap),margin=margin,bottom=z))
   if name=='ready':anchor=poses.copy()
   if phase!=name or i%120==0:print('STEP',i,name,np.round(p,5),gap,'z',z,flush=True)
   phase=name
   if name=='check':result['lift_m']=float(p[2]-anchor[0,2])
   if name=='settle':
    valid=margin>0 and abs(z-cfg['floor'])<.003 and corners[:,2].max()<cfg['rim'] and speed<.01 and spin<.15 and gap>.03
    stable=stable+1 if valid else 0
  result.update(success=bool(stable>=120),stable_ticks=stable,final_m=p.tolist(),margin_m=margin)
 except Exception as exc:
  result['error']=str(exc);traceback.print_exc()
 finally:
  (out/'trace.json').write_text(json.dumps(history))
  (out/'result.json').write_text(json.dumps(result,indent=2))

  print('RESULT',out.name,cfg['id'],result,flush=True)
try:
 for out in sorted((here/'runs').iterdir()):
  if not (out/'result.json').exists():trial(out)
finally:app.close()
