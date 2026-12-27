"""In-memory scene replay with synchronized, previously measured wrist frames."""
import sys,time,json
from pathlib import Path
h=Path(__file__).resolve().parent
work=h.parents[1]/'work'
sys.path.insert(0,str(h.parent/'Grid25'))
sys.argv=[sys.argv[0],"--portable-root",str(work/'vision-kit'),"--/app/enableTelemetry=false","--/isaac/startup/ros_bridge_extension=","--/persistent/app/viewport/displayOptions=0"]
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=False,window_width=1760,window_height=990,multi_gpu=False,limit_cpu_threads=6))
import omni.usd,omni.ui as ui,numpy as np
from sim.mirror_kinematics import apply_recorded_pose
from pxr import Gf,UsdGeom,Sdf
from omni.kit.viewport.utility import get_active_viewport_window,capture_viewport_to_file
try:
 ctx=omni.usd.get_context()
 ctx.open_stage(str(h.parent/'Grid25/scene.usda'))
 for _ in range(50):app.update()
 s=ctx.get_stage();s.SetEditTarget(s.GetSessionLayer())
 apply_recorded_pose(s,np.r_[np.load(h/'data/camera.npz')['q'],0,0])
 main=get_active_viewport_window()
 vp=main.viewport_api
 vp.fill_frame=False;vp.resolution=(960,720);vp.camera_path=Sdf.Path('/World/Overview')
 block=s.GetPrimAtPath('/World/Block')
 cases=json.loads((h/'data/truth.json').read_text())
 st=dict(i=0,n=0,play=True,last=0)
 win=ui.Window('Phase 1  |  Wrist RGB-D  |  Replay',width=760,height=805)
 def show(i):
  i=i%len(cases);st.update(i=i,last=time.monotonic())
  case=cases[i]
  if case:
   UsdGeom.Imageable(block).MakeVisible()
   for k,v in [('xformOp:scale',Gf.Vec3f(case['size'])),('xformOp:translate',Gf.Vec3d(*case['center'])),('xformOp:rotateZ',case['yaw']),('primvars:displayColor',[Gf.Vec3f(*case['color'])])]:block.GetAttribute(k).Set(v)
  else:UsdGeom.Imageable(block).MakeInvisible()
  picture.source_url=str(h/'panels'/f"{i:02}_{st['n']}.png")
  stat.text=f"  {i+1:02}/60    "+('25 mm grid' if i<27 else 'Random size + position' if i<54 else 'Empty control')+('   |   Noisy depth' if st['n'] else '   |   Clean depth')
  print('SHOW',i,st['n'],picture.source_url,flush=True)
 def pause():
  st.update(play=not st['play'],last=time.monotonic());btn.text='Pause' if st['play'] else 'Play'
 def step(i):
  if st['play']:pause()
  show(i)
 def toggle():
  st['n']=1-st['n'];show(st['i'])
 with win.frame:
  with ui.VStack(spacing=5):
   stat=ui.Label('Loading',height=26,style={'font_size':18})
   picture=ui.Image(str(h/'panels/00_0.png'),fill_policy=ui.FillPolicy.PRESERVE_ASPECT_FIT)
   with ui.HStack(height=34):
    ui.Button('Previous',clicked_fn=lambda:step(st['i']-1))
    btn=ui.Button('Pause',clicked_fn=pause)
    ui.Button('Next',clicked_fn=lambda:step(st['i']+1))
    ui.Button('Grid',clicked_fn=lambda:step(0))
    ui.Button('Random',clicked_fn=lambda:step(27))
    ui.Button('Empty',clicked_fn=lambda:step(54))
    ui.Button('Noise on/off',clicked_fn=toggle)
 for _ in range(10):app.update()
 win.dock_in(ui.Workspace.get_window(main.title),ui.DockPosition.RIGHT,.49)
 show(0)
 for _ in range(65):app.update()
 print('DOCKED',win.docked,flush=True)
 capture_viewport_to_file(vp,str(work/'vision_view.png'))
 while app.is_running():
  if st['play'] and time.monotonic()-st['last']>4:show(st['i']+1)
  app.update();time.sleep(.036)
except BaseException:
 import traceback
 traceback.print_exc()
finally:app.close()
