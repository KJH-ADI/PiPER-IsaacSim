import sys,json,random
from pathlib import Path
from runner import getlock
lock=getlock()
if not lock: raise SystemExit("Simulation busy")
h=Path(__file__).resolve().parent
out=h/'tray'
out.mkdir()
sys.path.insert(0,str(h.parent/'Grid25'))
sys.argv=[sys.argv[0],"--portable-root",str(h.parents[1]/'work/p2-kit'),"--/app/enableTelemetry=false","--/isaac/startup/ros_bridge_extension="]
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,multi_gpu=False,limit_cpu_threads=8))
import omni.usd,omni.replicator.core as rep,numpy as np
from pxr import UsdGeom,Gf
from sim.mirror_kinematics import apply_recorded_pose
from sim.sim_ik import IK
from simulation.vision import attach
try:
 ctx=omni.usd.get_context()
 ctx.open_stage(str(h.parent/'Grid25/scene.usda'))
 for _ in range(45):app.update()
 s=ctx.get_stage()
 s.SetEditTarget(s.GetSessionLayer())
 q=np.deg2rad(json.loads((h.parent/'Empty/poses.json').read_text())['current'])
 apply_recorded_pose(s,np.r_[q,0,0])
 cam='/World/Piper/link6/WideRGB'
 C=UsdGeom.Xformable(s.GetPrimAtPath(cam))
 T=IK(s).fk(q)@np.array(C.GetLocalTransformation()).T@np.diag([1,-1,-1,1])
 np.savez(out/'camera.npz',T=T,K=[911.16,911.176,657.291,373.834],q=q)
 print('CAM',T)
 rp=rep.create.render_product(cam,(1280,720))
 rgb,z=[attach(rp,k) for k in ('rgb','distance_to_image_plane')]
 for i in range(1):
  for _ in range(5):rep.orchestrator.step(delta_time=0,pause_timeline=True,rt_subframes=5)
  np.savez(out/f'{i:02}.npz',rgb=rgb.get_data()[:,:,:3],z=z.get_data())
  print('SAVED',i)
finally:app.close()
