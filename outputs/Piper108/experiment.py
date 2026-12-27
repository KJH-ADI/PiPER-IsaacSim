import motion,concurrent.futures
from league_score import grade
training=False
pi=learn.net(3,4);pi.load_state_dict(torch.load(here/'SAC.pt',weights_only=True));models={'SAC':pi.eval()}
def save(file,obj):
 tmp=file.with_suffix('.temp');tmp.write_text(json.dumps(obj));tmp.replace(file)
schedule=json.loads((here/'schedule.json').read_text())
(here/'frames').mkdir(exist_ok=True)
basebox=box.copy()
parts=[(p.GetAttribute('xformOp:translate'),np.array(p.GetAttribute('xformOp:translate').Get())) for r in roots for p in stage.GetPrimAtPath(r+'/Box').GetChildren() if p.GetName() in ('Bottom','XP','XM','YP','YM')]
print('parts',len(parts))
assert len(parts)==10
from pxr import Gf
def move(case):
 global box
 box=dict(basebox,xy=(np.array(basebox['xy'])+case['shift']).tolist())
 for at,x in parts:at.Set(Gf.Vec3d(*(x+np.r_[case['shift'],0.])))
def frame():
 render(4)
 files=[]
 for i,cam in enumerate(views):
  im=cam.get_data()[:,:,:3][:,:,::-1].copy()
  cv2.rectangle(im,(0,0),(640,38),(41,32,18),-1)
  cv2.putText(im,f"{jobs[i][1]}   |   {names[i] or 'done'}   |   {ticks/120:.1f} s",(15,27),0,.72,(186,245,144),2)
  for j,img in enumerate([im,cv2.resize(sensors[i][0].get_data()[:,:,:3][:,:,::-1],(640,360))]):
   f=f'frames/{tag}_{ticks}_{i}_{j}.jpg';cv2.imwrite(str(here/f),img);files.append(f)
 info=dict(msg=f'Isaac Sim    |    {batch+1}/81    ·    큐브 {len(ids)}개    ·    상자 이동 {case["shift"][0]*1000:+.0f}, {case["shift"][1]*1000:+.0f} mm',foot=f'완료 {batch*2}/162   |   완주  경로 연결 {wins[0]}/{batch}   ·   완만한 복귀 {wins[1]}/{batch}   |   가정 지연 {case["ticks"]*1000/120:.1f} ms   ·   응답 {case["tau"]*1000:.0f} ms',p=batch/len(schedule),files=[files[i] for i in [0,2,1,3]])
 save(here/'status.json',info)
 with (here/'frames.jsonl').open('a') as f:f.write(json.dumps(info)+'\n')
wins=[0,0]
count=0
for batch,case in enumerate(schedule):
 tag=f'run{batch:03d}';ids=case['ids'];seed=case['seed']
 mark=here/(tag+'.json')
 if mark.exists():
  for i,row in enumerate(json.loads(mark.read_text())):wins[i]+=row['success']
  continue
 jobs=[]
 for mode in ['Blend','SoftReturn']:
  out=here/f'{tag}_{mode}'
  if out.exists():out.rename(here/f'partial_{out.name}_{time.time_ns()}')
  jobs.append(('Initial',mode,out))
 t0=time.monotonic()
 world.stop();move(case);world.reset()
 rendered=0;ticks=0
 lanes=[episode(i,d,ids,'SAC',False,len(ids),seed) for i,(_,m,d) in enumerate(jobs)]
 while True:
  names=[next(g,None) for g in lanes]
  if not any(names):break
  world.step(render=False);rendered=0;ticks+=1
  if ticks==80 or ticks%410==0:frame()
 rows=[dict(grade(d),mode=m) for _,m,d in jobs]
 for i,row in enumerate(rows):wins[i]+=row['success']
 save(mark,rows)
 print('BATCH',tag,round(time.monotonic()-t0,1),rows,flush=True)
 if any(r['error'] and r['error'] not in ['RGB-D tray missing','no destination','no clear landing area','missing servo','missing cube','rejected servo','grip stop','No IK','stale observation'] for r in rows):raise RuntimeError('inspect')
 count+=1
 if count>=6 and batch<80:break
if batch==80:
 (here/'complete').touch()
print('FINISHED',flush=True)
