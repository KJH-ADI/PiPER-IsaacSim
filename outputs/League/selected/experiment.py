import importlib
importlib.invalidate_caches()
from online import Shared,SAC
from league_score import grade
agents={'PPO':Shared(here),'SAC':SAC(here)}
methods=['PPO','SAC','Mix']
def predict(m,d,k):
 def action(key):return learn.action(agents[key].pi,d,k)
 if m!='Mix':return action(m)
 a,b=map(action,methods[:2])
 return .5*(a+b)*min(1.,.00025/max(np.linalg.norm(a-b),1e-8))
cases=json.loads((here/'split.json').read_text())
def save(file,obj):
 tmp=file.with_suffix('.temp');tmp.write_text(json.dumps(obj));tmp.replace(file)
def record():
 global serial
 serial+=1
 render(5)
 files=[]
 for i,cam in enumerate(views):
  im=cam.get_data()[:,:,:3][:,:,::-1].copy()
  cv2.rectangle(im,(0,0),(640,38),(41,32,18),-1)
  cv2.putText(im,f"{jobs[i][0]}   |   start {len(jobs[i][1]['ids'])}   |   {names[i] or 'done'}",(15,27),0,.69,(186,245,144),2)
  f=f'frames/{tag}_{ticks}_{i}.jpg';cv2.imwrite(str(here/f),im);files.append(f)
 trays=list(jobs[0][2].rglob('free.jpg'))
 files.append(str(max(trays,key=lambda f:f.stat().st_mtime)) if trays else files[0])
 title=f'병렬 학습  {batch+1} / 9' if training else f'검증  {batch+1} / 18   ·   {batch*9} / 162판 완료'
 score='  ·  '.join(f"{m}  {sum(r['success'] for r in results if r['method']==m)} / {sum(1 for r in results if r['method']==m)}" for m in methods)
 if training:score='각 모델  '+str(agents['PPO'].total)+'개 행동 학습   ·   첫 파지 보정'
 info=dict(msg=f"Isaac Sim   |   {title}     ·     PPO {agents['PPO'].n}회  SAC {agents['SAC'].n}회 갱신",foot=score,p=(batch/27 if training else (9+batch)/27),files=files)
 save(here/'status.json',info)
 with (here/'frames.jsonl').open('a') as f:f.write(json.dumps(info)+'\n')
(here/'frames').mkdir(exist_ok=True)
serial=0;results=[]
for training in [True,False]:
 size=4 if training else 3
 for batch in range(9 if training else 18):
  tag=('T' if training else 'E')+f'{batch:02}'
  ck=here/(tag+'.pt');mark=here/(tag+'.json')
  if training and ck.exists():
   agents,rs=torch.load(ck,weights_only=False);torch.set_rng_state(rs);continue
  if not training and mark.exists():results.extend(json.loads(mark.read_text()));continue
  jobs=[]
  for j in range(size):
   scene=cases['train' if training else 'test'][batch*size+j]
   group=methods[:2] if training else methods
   shift=(batch+j)%len(group)
   for m in group[shift:]+group[:shift]:
    out=here/f'{tag}_{j}_{m}'
    if out.exists():out.rename(here/f'partial_{out.name}_{time.time_ns()}')
    jobs.append((m,scene,out))
  starttime=time.monotonic()
  world.stop();world.reset()
  rendered=0;ticks=0;finished=[None]*N
  lanes=[episode(i,d,c['ids'],m,False,1 if training else len(c['ids']),c['seed']) for i,(m,c,d) in enumerate(jobs)]
  while True:
   names=[next(g,None) for g in lanes]
   if not any(names):break
   world.step(render=False);rendered=0;ticks+=1
   if ticks==80 or ticks%650==0:record()
  rows=[grade(d) for _,_,d in jobs]
  if training:
   for m,agent in agents.items():
    agent.update([a if i<len(jobs) and jobs[i][0]==m else None for i,a in enumerate(finished)])
   torch.save((agents,torch.get_rng_state()),here/'pending.pt');(here/'pending.pt').replace(ck)
  else:results.extend(rows)
  save(mark,rows)
  print('BATCH',tag,round(time.monotonic()-starttime,2),sum(r['success'] for r in rows),flush=True)
  if sum(bool(r['error']) for r in rows)==len(rows):raise RuntimeError('batch errors')
  if training and batch==8:
   for m,a in agents.items():torch.save(a.pi.state_dict(),here/(m+'.pt'))
print('FINISHED',flush=True)
