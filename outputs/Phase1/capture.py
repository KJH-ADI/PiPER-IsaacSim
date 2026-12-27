import sys,json,random
from pathlib import Path
from runner import getlock
lock=getlock()
if not lock: raise SystemExit("Simulation busy")
h=Path(__file__).resolve().parent
out=h/'data'
out.mkdir()
sys.path.insert(0,str(h.parent/'Grid25'))
sys.argv=[sys.argv[0],"--portable-root",str(h.parents[1]/'work/vision-kit'),"--/app/enableTelemetry=false","--/isaac/startup/ros_bridge_extension="]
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
 q=np.deg2rad(json.loads((h.parent/'Empty/poses.json').read_text())['upper'])
 apply_recorded_pose(s,np.r_[q,0,0])
 cam='/World/Piper/link6/WideRGB'
 C=UsdGeom.Xformable(s.GetPrimAtPath(cam))
 T=IK(s).fk(q)@np.array(C.GetLocalTransformation()).T@np.diag([1,-1,-1,1])
 np.savez(out/'camera.npz',T=T,K=[911.16,911.176,657.291,373.834],q=q)
 print('CAM',T)
 xyz=lambda k:np.array(s.GetPrimAtPath('/World/'+k).GetAttribute('xformOp:translate').Get())
 table=xyz('Table')[2]+.02
 marks=np.array([xyz('Markers/'+m)[:2] for m in 'M276 M376 M492 M249 M375 M539 M212 M405 Mnew'.split()])
 block=s.GetPrimAtPath('/World/Block')
 rp=rep.create.render_product(cam,(1280,720))
 rgb,z=[attach(rp,k) for k in ('rgb','distance_to_image_plane')]
 r=random.Random(3071)
 colors=[[.86,.03,.02],[.02,.1,.8],[.02,.69,.07],[.98,.78,.02],[.83,.83,.83],[.12,.12,.12]]
 cases=[]
 for i in range(60):
  xy=marks[i%9] if i<27 else np.array([r.uniform(a,b) for a,b in zip(marks.min(0),marks.max(0))])
  d=.025 if i<27 else r.uniform(.015,.045)
  pos=[*xy,table+d/2]; yaw=r.uniform(0,90);color=colors[i%6]
  cases.append(dict(center=pos,size=d,yaw=yaw,color=color) if i<54 else None)
  (out/'truth.json').write_text(json.dumps(cases))
  if i>=54:block.SetActive(False)
  else:
   for k,v in [('xformOp:scale',Gf.Vec3f(d)),('xformOp:translate',Gf.Vec3d(*pos)),('xformOp:rotateZ',yaw),('primvars:displayColor',[Gf.Vec3f(*color)])]:block.GetAttribute(k).Set(v)
  for _ in range(4 if i==0 else 2):rep.orchestrator.step(delta_time=0,pause_timeline=True,rt_subframes=4)
  np.savez(out/f'{i:02}.npz',rgb=rgb.get_data()[:,:,:3],z=z.get_data())
  print('SAVED',i)
finally:app.close()
