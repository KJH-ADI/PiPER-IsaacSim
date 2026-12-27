import importlib,concurrent.futures
importlib.invalidate_caches()
import motion
from league_score import grade
exec((here/'livecore.py').read_text())
training=False
pi=learn.net(3,4);pi.load_state_dict(torch.load(here/'SAC.pt',weights_only=True));models={'SAC':pi.eval()}
pool=concurrent.futures.ThreadPoolExecutor(max_workers=2)
def save(file,obj):
 tmp=file.with_suffix('.temp');tmp.write_text(json.dumps(obj));tmp.replace(file)
def frame():
 render(5)
 files=[]
 for i,cam in enumerate(views):
  im=cam.get_data()[:,:,:3][:,:,::-1].copy()
  cv2.rectangle(im,(0,0),(640,38),(41,32,18),-1)
  cv2.putText(im,f"{jobs[i][1]}   |   {names[i] or 'done'}   |   {ticks/120:.1f} s",(15,27),0,.72,(186,245,144),2)
  f=f'frames/{tag}_{ticks}_{i}.jpg';cv2.imwrite(str(here/f),im);files.append(f)
  w=f'frames/{tag}_{ticks}_w{i}.jpg'
  cv2.imwrite(str(here/w),cv2.resize(sensors[i][0].get_data()[:,:,:3][:,:,::-1],(640,360)))
  files.append(w)
 info=dict(msg=f'PiPER   ·   Isaac Sim   |   {batch+1}/{len(schedule)}    ·    큐브 {len(ids)}개    ·    SAC 고정',foot='위쪽은 전체 동작, 아래쪽은 손목 카메라    |    표시 시간은 시뮬레이션 시간',p=batch/len(schedule),files=[files[i] for i in [0,2,1,3]])
 save(here/'status.json',info)
 with (here/'frames.jsonl').open('a') as f:f.write(json.dumps(info)+'\n')
(here/'frames').mkdir(exist_ok=True)
schedule=json.loads((here/'schedule.json').read_text())
for batch,(tag,ids,seed,pair) in enumerate(schedule):
 mark=here/(tag+'.json')
 if mark.exists():continue
 jobs=[]
 for mode in pair:
  out=here/f'{tag}_{mode}'
  if out.exists():out.rename(here/f'partial_{out.name}_{time.time_ns()}')
  jobs.append(('Initial',mode,out))
 t0=time.monotonic()
 world.stop();world.reset()
 rendered=0;ticks=0
 lanes=[episode(i,d,ids,'SAC',False,len(ids),seed) for i,(_,m,d) in enumerate(jobs)]
 while True:
  names=[next(g,None) for g in lanes]
  if not any(names):break
  world.step(render=False);rendered=0;ticks+=1
  if ticks==80 or ticks%265==0:frame()
 rows=[dict(grade(d),mode=m) for _,m,d in jobs]
 save(mark,rows)
 print('BATCH',tag,round(time.monotonic()-t0,1),rows,flush=True)
 if all(r['error'] for r in rows):raise RuntimeError('batch failure')
pool.shutdown()
(here/'complete').touch()
print('FINISHED',flush=True)
