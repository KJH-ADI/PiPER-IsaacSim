def render(n):
 global rendered
 for _ in range(max(n-rendered,0)):world.render()
 rendered=max(n,rendered)
qs=json.loads((here.parent/'Empty/poses.json').read_text())
scan=[np.deg2rad(qs[k]).tolist() for k in ['current','upper']]
scan[0]=np.deg2rad(json.loads((here.parent/"Observe/settings.json").read_text())["joints_deg"]).tolist()
from noise import perturb
def sense(out,key,q,rng,c):
 rgbA,zA=sensors[c['lane']]
 render(4)
 rgb=rgbA.get_data()[:,:,:3].copy();z=zA.get_data().copy()
 assert rgb.shape==(720,1280,3) and z.shape==(720,1280)
 if rng is not None:return pool.submit(decode,out,key,q.copy(),dict(c),rgb,z)
 return decode(out,key,q,c,rgb,z)
def decode(out,key,q,c,rgb,z):
 if c['regime']!='Clean':z=perturb(rgb,z,key,c['seed']+c['k']*1000000)
 err=np.eye(4)
 err[:3,:3]=R.from_euler('y',.2*c['cal'],degrees=True).as_matrix()
 err[0,3]=.0007*c['cal']
 T=plan.ik.fk(q)@nom@err
 cv2.imwrite(str(out/(key+'.jpg')),rgb[:,:,::-1])
 if key=='tray':
  from fusion_retry import run
  box=run(rgb,z,K,T)
  if not box:raise ValueError('RGB-D tray missing')
  (out/'box.json').write_text(json.dumps(box))
  im=rgb[:,:,::-1].copy()
  cv2.polylines(im,[np.int32(box['uv'])],True,(80,240,50),4)
  cv2.drawMarker(im,tuple(np.int32(box['center'])),(25,55,230),0,42,5)
  cv2.imwrite(str(out/'tray_estimate.png'),im)
  c['dest']=vacancy(rgb,z,T,box,c,im,out)
  return np.array([box['x'],box['y']])/1000,(box['height']-18.169)/1000,(None,np.array([box['length'],box['width']])/1000)
 red=(rgb[:,:,0]>rgb[:,:,1].astype(float)*1.35)&(rgb[:,:,0]>rgb[:,:,2].astype(float)*1.35)&(rgb[:,:,0]>65)
 # separate instances, reconstruct visible top surfaces from depth
 blobs=cv2.findContours(red.astype('uint8'),0,2)[0]
 found=[]
 for b in blobs:
  if cv2.contourArea(b)<160:continue
  m=np.zeros(z.shape,'uint8');cv2.drawContours(m,[b],0,1,-1)
  j,i=np.where((m>0)&(z>.145)&(z<1.))
  if len(i)<80:continue
  rays=np.c_[(i+.5-K[2])/K[0],(j+.5-K[3])/K[1],np.ones_like(j)]@T[:3,:3].T
  pt=T[:3,3]+rays*z[j,i,None]
  valid=(pt[:,2]>surface+.005)&(pt[:,2]<surface+.05)
  if valid.sum()<80:continue
  top=np.percentile(pt[valid,2],82)
  ray=rays[abs(pt[:,2]-top)<.0015]
  if len(ray)<60:continue
  xy=(T[:3,3]+ray*((top-T[2,3])/ray[:,2,None]))[:,:2]
  (x,y),(w,h),ang=cv2.minAreaRect(xy.astype('f'))
  if .245<x<.53 and -.135<y<.13 and .015<min(w,h)<=max(w,h)<.036:
   found.append(dict(center=[x,y,(top+surface)/2],height=top-surface,size=(w+h+2*(top-surface))/4,yaw=ang%90))
 return found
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
def shorten(path):
 # Keep grasp checks and full one-second settlement. Blend the align/approach boundary only.
 from scipy.ndimage import gaussian_filter1d
 path=[row for row in path if row[0]!='ready']
 start=next(i for i,r in enumerate(path) if r[0]=='approach')
 q=np.array([r[1] for r in path])
 sm=gaussian_filter1d(q,10,axis=0)
 for i in range(start-48,start+48):
  t=.5+.5*np.cos(np.pi*(i-start)/48)
  q[i]+=t*(sm[i]-q[i])
  path[i][1]=q[i].tolist()
  path[i][3]=((q[i]-q[i-1])*120).tolist()
 return path[:-72]
surface=-.01816882938829686
P=np.array([p.GetAttribute('xformOp:translate').Get() for p in stage.GetPrimAtPath(roots[0]+'/Markers').GetChildren() if p.GetName()!='BoxCorner'])[:,:2]
assert len(P)==9
box=json.load(open(here.parent/'Observe/settings.json'))['box']
rot=R.from_euler('z',box['angle'],degrees=True).as_matrix()[:2,:2]
corners=np.array(list(itertools.product([-.0125,.0125],repeat=3)))
import learn
def episode(lane,out,ids,method,fast,limit,seed):
 arm=arms[lane];blocks=groups[lane];origin=origins[lane]
 out.mkdir()
 result=dict(case=case,box=box,slots=ids,method=method,fast=fast,picks=[],seed=seed)
 mode=jobs[lane][1];result['mode']=mode
 lag=12 if mode in ('Async','Combo') else 0
 regime=jobs[lane][0];result['condition']=regime
 c=dict(seed=seed,cal=0,lane=lane,used=[],regime=regime)

 surface_api.GetStaticFrictionAttr().Set(.75);surface_api.GetDynamicFrictionAttr().Set(.675)

 idx=[arm.dof_names.index('joint'+str(j)) for j in range(1,9)]
 a,u=map(np.array,scan)
 actual=np.r_[a,0.,0.]
 targets=[];velocity=[];qs=[];phases=[];snaps=[]
 def cmd(q,w,v):
  pos=np.zeros(8);vel=np.zeros(8);pos[idx]=[*q,w/2,-w/2];vel[idx[:6]]=v
  arm.apply_action(ArticulationAction(joint_positions=pos,joint_velocities=vel))
  return pos
 arm.set_joint_positions(cmd(a,0,np.zeros(6)));arm.set_joint_velocities(np.zeros(8))
 for j,b in enumerate(blocks):
  pos=[*P[ids[j]-1],surface+.0125] if j<len(ids) else [3.7+.06*j,0,.0125]
  b.set_world_pose(position=np.array(pos)+origin,orientation=R.from_euler("z",case["angles"][j] if j<len(ids) else 0,degrees=True).as_quat()[[3,0,1,2]])
  b.set_linear_velocity(np.zeros(3));b.set_angular_velocity(np.zeros(3))
 def state():
  return np.array([np.r_[*b.get_world_pose(),b.get_linear_velocity(),b.get_angular_velocity()] for b in blocks[:len(ids)]])-np.r_[origin,np.zeros(10)]
 from collections import deque
 bias=np.deg2rad(case['bias']);alpha=1-np.exp(-1/(120*case['tau']))
 filt=a.copy();vf=np.zeros(6);applied=[]
 queue=deque([(a.copy(),np.zeros(6),0)]*case['ticks'])
 def step(name,q,w=0,v=np.zeros(6)):
  nonlocal actual
  queue.append((q,v,w))
  delayed,speed,gap=queue.popleft()
  filt[:]+=alpha*(np.asarray(delayed)+bias-filt)
  vf[:]+=alpha*(np.asarray(speed)-vf)
  applied.append(filt.copy())
  cmd(filt,gap,vf);yield name;actual=arm.get_joint_positions()[idx]
  targets.append(q);velocity.append(v);qs.append(actual);phases.append(name)
 def traverse(q0,q1,n,opening=0):
  n=max(n,int(np.max(abs(q1-q0))*160));prev=q0
  if mode in ('Ruckig','Combo','Flow','SoftReturn') and n>=300:
   seq=motion.segment(q0,q1,mode)
   if len(seq)<n:
    for j,(q,v) in enumerate(seq):
     f=(j+1)/len(seq)
     yield from step('return',np.array(q),opening*(1-10*f**3+15*f**4-6*f**5),np.array(v))
    return
  for t in np.arange(1,n+1)/n:
   f=t**3*(10-15*t+6*t*t);q=q0+(q1-q0)*f
   yield from step('return',q,opening*(1-f),(q-prev)*120);prev=q
 def certify():
  z=np.array(snaps[-120:])
  xyz=z[:,:,:3,None].transpose(0,1,3,2)+corners@R.from_quat(z[:,:,[4,5,6,3]].reshape(-1,4)).as_matrix().transpose(0,2,1).reshape(120,len(ids),3,3)
  inside=(np.abs((xyz[:,:,:,:2]-box['xy'])@rot)<(np.array(box['dims'][:2])/2-.003)).all((0,2,3))
  stable=(np.linalg.norm(z[:,:,7:10],axis=2)<.01)&(np.linalg.norm(z[:,:,10:13],axis=2)<.15)
  return np.where(inside & stable.all(0) & (xyz[:,:,:,2].min((0,2))>surface+.001)&(xyz[:,:,:,2].max((0,2))<surface+box['dims'][2]))[0].tolist()
 try:
  for _ in range(72):yield from step('tray',a)
  c['k']=0; center,rim,rect=sense(out,'tray',actual[:6],None,c)
  yield from traverse(a,u,168)
  for _ in range(72):yield from step('observe',u)
  for k in range(limit+1):
   d=out/f'p{k}';d.mkdir()
   if k and k<limit:
    yield from traverse(u,a,168)
    for _ in range(50):yield from step('tray',a)
    c['k']=k;center,rim,rect=sense(d,'tray',actual[:6],None,c)
    yield from traverse(a,u,168)
    for _ in range(50):yield from step('observe',u)
   objs=sense(d,'observe',actual[:6],None,c)
   print('OBS',out.name,k,len(objs),flush=True)
   if k>=limit:break
   if not objs:raise ValueError('missing cube')
   objs.sort(key=lambda o: (round(o['center'][0]/.06),o['center'][1]))
   obj=objs[0]
   offset=np.array(offsets[(seed+k)%5])*.001 if regime in ('Initial','Persistent') else np.zeros(2)
   target=np.array(obj['center'][:2])-offset
   cfg=dict(xy=target.tolist(),size=obj['size'],yaw=obj['yaw'],table=surface,box=center.tolist(),rim=rim,edges=sorted(rect[1],reverse=True),scan=scan)
   cfg.update(clearance=.004,boxyaw=c['yaw'])
   dest=c['dest']
   c['used'].append(dest.tolist())
   cfg['box']=dest.tolist()
   path=plan.solve(cfg)[312:]
   path=motion.modify(path,u,mode)
   start=next(j for j,p in enumerate(path) if p[0]=='approach')
   # Ground truth used only in scoring and replay labels.
   truth=state();bi=int(np.linalg.norm(truth[:,:2]-obj['center'][:2],axis=1).argmin())
   rec=dict(bias=offset.tolist(),raw=obj['center'][:2],dest=dest.tolist(),count=len(objs),initial=cfg['xy'],truth=truth[bi,:2].tolist(),id=bi,updates=[],begin=len(qs))
   result['picks'].append(rec)
   for i,(name,q,w,v) in enumerate(path):
    if method!='Geo' and i in (start,start+48,start+88):
     capture=i
     measured=sense(d,'servo'+str(len(rec['updates'])),actual[:6],lag or None,c)
    if i-lag in (start,start+48,start+88):
     if i-capture!=lag or lag>18:raise ValueError('stale observation')
     ready=not lag or measured.done()
     obs=measured.result(timeout=1) if lag else measured
     o=min(obs,key=lambda t:np.linalg.norm(t['center'][:2]-target),default=None)
     if not o:raise ValueError('missing servo')
     if regime=='Persistent':o['center'][:2]=(np.array(o['center'][:2])-offset).tolist()
     delta=np.array(o['center'][:2])-target
     if np.linalg.norm(delta)>=.009 or abs(o['size']-cfg['size'])>=.006:raise ValueError('rejected servo')
     extra=learn.action(models[method],delta,len(rec['updates'])) if method in models else np.zeros(2)
     move=.65*delta+extra
     adjust(path,i,move);target+=move
     rec['updates'].append(dict(frame=capture,applied=i,ready=ready,obs=o['center'][:2],residual=extra.tolist(),target=target.tolist()))
     name,q,w,v=path[i]
    if name=='grasp' and path[i-1][0]!='grasp':
     t=plan.ik.fk(actual[:6]);rec['mm']=float(1000*np.linalg.norm((t[:3,3]+.13503*t[:3,2])[:2]-truth[bi,:2]))
    if name in ('lift','check','carry','lower') and abs(actual[6]-actual[7]-cfg['size'])>.006:raise ValueError('grip stop')
    yield from step(name,q,w,v)
    if name=='check' and 'lift' not in rec:rec['lift']=float(state()[bi,2]-truth[bi,2])
    if name=='settle' and i>=len(path)-120:snaps.append(state())
   rec['inside']=certify()
   if training:finished[lane]=rec
   print('PICK',out.name,k,rec['mm'],rec['inside'],flush=True)
   if training:break
   yield from traverse(np.array(q),u,300,w)
   for _ in range(45):yield from step('observe',u)
 except Exception as e:
  traceback.print_exc();result['error']=str(e)
 finally:
  result.update(seconds=len(qs)/120,final=state().tolist())
  np.savez_compressed(out/'motion.npz',q=qs,filtered=applied,target=targets,velocity=velocity,phase=phases,settle=snaps)
  (out/'result.json').write_text(json.dumps(result,indent=2))
  print('DONE',out.name,result.get('error'),flush=True)
offsets=[v['delta'] for v in json.load(open(here.parent/'Real5Sim/measure.json'))]
