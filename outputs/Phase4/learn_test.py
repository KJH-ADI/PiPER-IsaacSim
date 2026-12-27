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

omni.usd.get_context().open_stage(str(here/'scene.usda'))
for _ in range(35):app.update()
from pxr import UsdShade,UsdPhysics,PhysxSchema,Sdf
stage=omni.usd.get_context().get_stage()
def material(name,objects):
 mat=UsdShade.Material.Define(stage,'/World/'+name)
 api=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
 api.CreateRestitutionAttr(0.)
 api.CreateStaticFrictionAttr(1.2);api.CreateDynamicFrictionAttr(1.08)
 PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr("min")
 for key in objects:
  prim=stage.GetPrimAtPath('/World/'+key)
  UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,UsdShade.Tokens.strongerThanDescendants,'physics')
 return api
material('Pads',['Piper/link7','Piper/link8'])
for i in (7,8):
 mesh=stage.GetPrimAtPath(f'/World/Piper/link{i}/collisions/link{i}/node_STL_BINARY_')
 if mesh:print('PAD',UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial('physics')[0])
surface_api=material('Variable',['Block'])
world=World(stage_units_in_meters=1,physics_dt=1/120,rendering_dt=1/120)
arm=world.scene.add(Robot(prim_path='/World/Piper',name='robot'))
cube=world.scene.add(SingleRigidPrim(prim_path='/World/Block',name='cube'))
import omni.replicator.core as rep,os,cv2,time
sys.path[:0]=[str(here),str(here.parent/'Phase1')]
from simulation.vision import attach
from pxr import UsdGeom
cam="/World/Piper/link6/WideRGB"
from vision import detect,infer
import plan
base=np.array(UsdGeom.Xformable(stage.GetPrimAtPath(cam)).GetLocalTransformation()).T
nom=base@np.diag([1,-1,-1,1])
K=[911.16,911.176,657.291,373.834]
rp=rep.create.render_product(cam,(1280,720))
rgbA,zA=[attach(rp,k) for k in ('rgb','distance_to_image_plane')]
qs=json.loads((here.parent/'Empty/poses.json').read_text())
scan=[np.deg2rad(qs[k]).tolist() for k in ['current','upper']]
scan[0]=np.deg2rad(json.loads((here.parent/"Observe/settings.json").read_text())["joints_deg"]).tolist()
from noise import perturb
def sense(out,key,q,rng,c):
 for _ in range(7):world.render()
 rgb=rgbA.get_data()[:,:,:3].copy();z=zA.get_data().copy()
 assert rgb.shape==(720,1280,3) and z.shape==(720,1280)
 z=perturb(rgb,z,key,c['seed'])
 T=plan.ik.fk(q)@nom
 cv2.imwrite(str(out/(key+'.jpg')),rgb[:,:,::-1])
 np.savez(out/(key+'.npz'),z=z,T=T,q=q)
 if key=='tray':
  np.save(out/'raw_tray.npy',rgb)
  from fusion_retry import run
  box=run(rgb,z,K,T)
  if not box:raise ValueError('RGB-D tray missing')
  (out/'box.json').write_text(json.dumps(box))
  im=rgb[:,:,::-1].copy()
  cv2.polylines(im,[np.int32(box['uv'])],True,(80,240,50),4)
  cv2.drawMarker(im,tuple(np.int32(box['center'])),(25,55,230),0,42,5)
  cv2.imwrite(str(out/'tray_estimate.png'),im)
  return np.array([box['x'],box['y']])/1000,(box['height']-18.169)/1000,(None,np.array([box['length'],box['width']])/1000)
 red=(rgb[:,:,0]>rgb[:,:,1].astype(float)*1.35)&(rgb[:,:,0]>rgb[:,:,2].astype(float)*1.35)&(rgb[:,:,0]>65)
 z[(rgb[:,:,2].astype(float)>rgb[:,:,0]*1.25)&(rgb[:,:,2]>60)]=0
 obj=infer(rgb,z,T,K)[3]
 if obj:
  X,Y,Z=obj['center']
  a,b,d=T[:3,:3].T@(np.array([X,Y,Z+obj['height']/2])-T[:3,3])
  x,y=int(K[0]*a/d+K[2]),int(K[1]*b/d+K[3])
  if not (6<x<1274 and 6<y<714 and red[y-5:y+5,x-5:x+5].mean()>.35):obj=None
 print('IMAGE',key,obj,flush=True)
 return obj
def adjust(path,i,delta):
 # Move the remaining approach target smoothly, retain correction through grasp then fade on lift.
 start=next(j for j in range(i,len(path)) if path[j][0]=='grasp')
 lift=next(j for j in range(start,len(path)) if path[j][0]=='lift')
 end=next(j for j in range(lift,len(path)) if path[j][0]=='check')
 grid=np.unique(np.r_[np.linspace(i,start,10),np.linspace(start,lift,3),np.linspace(lift,end,10)].astype(int))
 offsets=[]
 for j in grid:
  q=np.array(path[j][1]);t=plan.ik.fk(q);x=t[:3,3]+t[:3,2]*.13503
  k=min(1.,(j-i)/50,(end-j)/(end-lift))
  new=plan.ik.solve(x+np.r_[delta,0]*k*k*(3-2*k),q,t[:3,:3])
  offsets.append(new-q)
 sp=plan.CubicSpline(grid,offsets,bc_type='clamped')
 ix=np.arange(i,end)
 for j,dq,dv in zip(ix,sp(ix),sp(ix,1)):
  path[j][1]=(np.array(path[j][1])+dq).tolist()
  path[j][3]=(np.array(path[j][3])+dv*120).tolist()
def trial(out,c,servo):
 history=[];meas=[];result=dict(success=False,servo=servo,scene=c['scene'],group=c['group'],updates=meas)
 rng=np.random.default_rng(c['seed'])
 b=c['box'];surface=-.01816882938829686
 rot=R.from_euler('z',b['angle'],degrees=True).as_matrix()
 offsets=np.array(list(itertools.product([-.0125,.0125],repeat=3)))
 try:
  world.stop()
  stage.GetPrimAtPath('/World/Block').GetAttribute('physics:mass').Set(c['grams']/1000)
  surface_api.GetStaticFrictionAttr().Set(c['mu']);surface_api.GetDynamicFrictionAttr().Set(c['mu']*.9)
  world.reset()
  idx=[arm.dof_names.index('joint'+str(j)) for j in range(1,9)]
  def cmd(q,w,v):
   a=np.zeros(8);vel=np.zeros(8);a[idx]=[*q,w/2,-w/2];vel[idx[:6]]=v
   arm.apply_action(ArticulationAction(joint_positions=a,joint_velocities=vel))
   return a
  arm.set_joint_positions(cmd(scan[0],0,np.zeros(6)));arm.set_joint_velocities(np.zeros(8))
  for body,xy,angle in [(cube,c['xy'],c['yaw'])]:
   body.set_world_pose(position=np.array([*xy,surface+.0125]),orientation=R.from_euler('z',angle,degrees=True).as_quat()[[3,0,1,2]])
   body.set_linear_velocity(np.zeros(3));body.set_angular_velocity(np.zeros(3))
  def step(name,q,w,v):
   cmd(q,w,v);world.step(render=False)
   actual=arm.get_joint_positions()[idx]
   poses=np.array([np.concatenate(body.get_world_pose()) for body in (cube,)])
   p=poses[0,:3];gap=actual[6]-actual[7]
   corners=offsets@R.from_quat(poses[0,[4,5,6,3]]).as_matrix().T+p
   margin=float((np.array(b['dims'][:2])/2-.003-np.abs((corners[:,:2]-b['xy'])@rot[:2,:2])).min())
   z=float(corners[:,2].min());speed=float(np.linalg.norm(cube.get_linear_velocity()));spin=float(np.linalg.norm(cube.get_angular_velocity()))
   history.append(dict(phase=name,q=actual.tolist(),objects=poses.tolist(),speed=speed,spin=spin,gap=float(gap),margin=margin,bottom=z,top=float(corners[:,2].max())))
   return actual
  a,u=map(np.array,scan)
  for k in range(72):actual=step('tray_scan',a,0,np.zeros(6))
  center,rim,rect=sense(out,'tray',actual[:6],rng,c)
  for k in range(1,169):
   t=k/168
   actual=step('cube_scan',a+(u-a)*t**3*(10-15*t+6*t*t),0,(u-a)*30*t*t*(1-t)**2/1.4)
  for k in range(72):actual=step('observe',u,0,np.zeros(6))
  result['attempts']=[]
  for attempt in [0,1]:
   key='retry' if attempt else 'observe'
   obj=sense(out,key,actual[:6],rng,c)
   if not obj: raise ValueError('no target')
   cfg=dict(xy=obj['center'][:2],size=obj['size'],yaw=obj['yaw'],table=obj['center'][2]-obj['height']/2,box=center.tolist(),rim=rim,edges=sorted(rect[1],reverse=True),scan=scan)
   result['retry' if attempt else 'initial']=cfg
   path=plan.solve(cfg)[312:]
   target=np.array(cfg['xy'])
   start=next(j for j,p in enumerate(path) if p[0]=='approach')
   grasp=next(j for j,p in enumerate(path) if p[0]=='grasp')
   entry=dict(start=len(history),obs=obj)
   result['attempts'].append(entry)
   failed=False
   for i,(name,q,w,v) in enumerate(path):
    # Fault injector only, never consulted by detector or planner.
    if i==start-60 and attempt==0 and c['group']=='move':
     pos,ori=cube.get_world_pose();pos[1]+=.052 if pos[1]<0 else -.052
     cube.set_world_pose(position=pos,orientation=ori)
     result['moved_at']=len(history)
    if servo and i in (start,start+48,start+88):
     obj=sense(out,'servo'+str(len(meas)),actual[:6],rng,c)
     rec=dict(tick=len(history),obs=obj)
     meas.append(rec)
     if obj:
      delta=np.array(obj['center'][:2])-target
      if np.linalg.norm(delta)<.009 and abs(obj['size']-cfg['size'])<.006:
       if c['group'] in ('ppo','sac'):
        residual=learn.action(models[c['group']],delta,(i-start)//44)
        rec['residual']=residual.tolist()
        delta=.65*delta+residual
       else:delta*=.65
       adjust(path,i,delta);target+=delta
       rec.update(delta=delta.tolist(),target=target.tolist())
     name,q,w,v=path[i]
    if name=='grasp' and (c['group']=='repeat' or (attempt==0 and c['group']=='open')):
     w=path[grasp-1][2]
    if name in ('carry','lower') and not cfg['size']-.006<actual[6]-actual[7]<cfg['size']+.006:raise ValueError('lost grip')
    if name=='lift' and path[i-1][0]=='grasp':
     gap=float(np.median([p['gap'] for p in history[-12:]]))
     failed=abs(gap-cfg['size'])>.006
     entry.update(gap=gap,tick=len(history),failed=bool(failed))
     if failed:
      print('GRIP STOP',out,attempt,gap,flush=True)
      if attempt:raise ValueError('retry limit')
      # Open then reverse the executed approach to the upper view. No cube reset.
      width=path[grasp-1][2]
      for t in np.linspace(0,1,60):
       actual=step('reopen',path[grasp-1][1],gap+(width-gap)*t*t*(3-2*t),np.zeros(6))
      for _,rq,rw,rv in reversed(path[:grasp]):
       actual=step('backtrack',rq,rw,-np.array(rv))
      for _ in range(72):actual=step('rescan',u,0,np.zeros(6))
      break
    actual=step(('retry_' if attempt else '')+name,q,w,v)
    if name=='check':result['lift']=history[-1]['bottom']-surface
   if not failed:break
  result['success']=bool(result.get('lift',0)>.07 and all(p['margin']>0 and abs(p['bottom']-surface-.003)<.003 and p['top']<surface+b['dims'][2] and p['speed']<.01 and p['spin']<.15 for p in history[-120:]))
 except Exception as e:
  traceback.print_exc();result['error']=str(e)
 finally:
  (out/'trace.json').write_text(json.dumps(history))
  (out/'result.json').write_text(json.dumps(result,indent=2))
  print('RESULT',out.name,result.get('error'),result['success'],flush=True)
try:
 import learn
 if os.getenv('TRAIN')=='1':learn.main()
 models=learn.load() if (here/'SAC.pt').exists() else {}
 root=here/os.getenv('GROUP','trials');root.mkdir(exist_ok=True)
 cases=json.loads((here/'schedule.json').read_text())
 for k in map(int,os.getenv('IDS',','.join(map(str,range(36)))).split(',')):
  for mode in [cases[k]['servo']]:
   d=root/f'{k+1:02}_1';d.mkdir();trial(d,cases[k],mode)
finally:app.close()
