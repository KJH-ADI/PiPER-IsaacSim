import sys,json,random
from pathlib import Path
from runner import getlock
lock=getlock()
if not lock: raise SystemExit("Simulation busy")
h=Path(__file__).resolve().parent
out=h/'tray'
out.mkdir()
sys.path.insert(0,str(h.parents[1]/'Grid25'))
sys.argv=[sys.argv[0],"--portable-root",str(h.parents[2]/'work/p3-kit'),"--/app/enableTelemetry=false","--/isaac/startup/ros_bridge_extension="]
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,multi_gpu=False,limit_cpu_threads=8))
import omni.usd,omni.replicator.core as rep,numpy as np
from pxr import UsdGeom,Gf
from sim.mirror_kinematics import apply_recorded_pose
from sim.sim_ik import IK
from simulation.vision import attach
try:
 ctx=omni.usd.get_context()
 ctx.open_stage(str(h.parent/'scene.usda'))
 for _ in range(45):app.update()
 s=ctx.get_stage()
 s.SetEditTarget(s.GetSessionLayer())
 q=np.deg2rad(json.loads((h.parents[1]/'Empty/poses.json').read_text())['current'])
 apply_recorded_pose(s,np.r_[q,0,0])
 cam='/World/Piper/link6/WideRGB'
 C=UsdGeom.Xformable(s.GetPrimAtPath(cam))
 T=IK(s).fk(q)@np.array(C.GetLocalTransformation()).T@np.diag([1,-1,-1,1])
 np.savez(out/'camera.npz',T=T,K=[911.16,911.176,657.291,373.834],q=q)
 print('CAM',T)
 rp=rep.create.render_product(cam,(1280,720))
 rgb,z=[attach(rp,k) for k in ('rgb','distance_to_image_plane')]
 sys.path.insert(0,str(h.parent))
 from layout3 import apply
 r=random.Random(31028);U=r.uniform
 palette=dict(red=[.75,.04,.03],blue=[.03,.15,.72],green=[.04,.6,.09],yellow=[.95,.65,.03],purple=[.42,.07,.64],grey=[.15,.15,.15],white=[.87,.87,.87],cyan=[.04,.62,.68],orange=[.93,.29,.02])
 names=list(palette)*3;r.shuffle(names)
 boxes=[dict(xy=[U(.285,.365),U(-.365,-.275)],angle=U(-90,90),dims=[U(.120,.17),U(.085,.112),U(.048,.065)],color=palette[n],name=n) for n in names]
 (h/'boxes.json').write_text(json.dumps(boxes,indent=1))
 cubes=json.loads((h.parents[1]/'Phase1/data/truth.json').read_text())[27:54]
 block=s.GetPrimAtPath('/World/Block')
 for view in ['tray']:
  if view=='upper':
   q=np.deg2rad(json.loads((h.parents[1]/'Empty/poses.json').read_text())['upper'])
   apply_recorded_pose(s,np.r_[q,0,0])
   out=h/'upper';out.mkdir()
   np.savez(out/'camera.npz',T=IK(s).fk(q)@np.array(C.GetLocalTransformation()).T@np.diag([1,-1,-1,1]),K=[911.16,911.176,657.291,373.834],q=q)
  for i,(b,c) in enumerate(zip(boxes,cubes)):
   apply(s,b)
   for k,v in [('xformOp:scale',Gf.Vec3f(c['size'])),('xformOp:translate',Gf.Vec3d(*c['center'])),('xformOp:rotateZ',c['yaw']),('primvars:displayColor',[Gf.Vec3f(*c['color'])])]:block.GetAttribute(k).Set(v)
   for _ in range(5 if not i else 2):rep.orchestrator.step(delta_time=0,pause_timeline=True,rt_subframes=4)
   np.savez(out/f'{i:02}.npz',rgb=rgb.get_data()[:,:,:3],z=z.get_data())
   print('SAVED',view,i)
finally:app.close()
