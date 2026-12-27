import sys,json,random
from pathlib import Path
from runner import getlock
lock=getlock()
if not lock: raise SystemExit("Simulation busy")
h=Path(__file__).resolve().parent
out=h

sys.path.insert(0,str(h.parent/'Grid25'))
sys.argv=[sys.argv[0],"--portable-root",str(h.parents[1]/'work/rckit'),"--/app/enableTelemetry=false","--/isaac/startup/ros_bridge_extension="]
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,multi_gpu=False,limit_cpu_threads=6))
import omni.usd,omni.replicator.core as rep,numpy as np
from pxr import UsdGeom,Gf
from simulation.vision import attach
from PIL import Image
import os
sys.path.insert(0,str(h.parent/'Phase3'))
from layout3 import apply
try:
 ctx=omni.usd.get_context()
 ctx.open_stage(str(h/'layouts/preview.usda'))
 for _ in range(45):app.update()
 s=ctx.get_stage();s.SetEditTarget(s.GetSessionLayer())
 cam='/World/Piper/link6/WideRGB'
 name='view'
 rp=rep.create.render_product(cam,(1280,720))
 rgb,z=[attach(rp,k) for k in ('rgb','distance_to_image_plane')]
 for _ in range(5):rep.orchestrator.step(delta_time=0,pause_timeline=True,rt_subframes=5)
 Image.fromarray(rgb.get_data()[:,:,:3]).save(h/(name+'_sim.png'))
 np.save(h/(name+'_sim.npy'),z.get_data())
 print('DONE')
finally:app.close()
