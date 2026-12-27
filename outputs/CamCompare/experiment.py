import importlib
importlib.invalidate_caches()
from league_score import grade
models={}
for m in ('PPO','SAC'):
 pi=learn.net(3,4);pi.load_state_dict(torch.load(here/(m+'.pt'),weights_only=True));models[m]=pi.eval()
torch.set_num_threads(1)
training=False
conditions=dict(Clean='추가 오차 없음',Depth='깊이 흔들림과 누락',Initial='깊이 오차 + 초기 어긋남',Persistent='깊이 오차 + 지속 어긋남')
methods=['Geo','Servo','PPO','SAC']
cases,batches=json.loads((here/'schedule.json').read_text())
def save(file,obj):
 tmp=file.with_suffix('.temp');tmp.write_text(json.dumps(obj));tmp.replace(file)
def frame():
 render(5)
 files=[]
 for i,cam in enumerate(views):
  im=cam.get_data()[:,:,:3][:,:,::-1].copy()
  cv2.rectangle(im,(0,0),(640,38),(41,32,18),-1)
  cv2.putText(im,f"{jobs[i][1]}   |   {names[i] or 'done'}   |   {len(c['ids'])} cubes",(15,27),0,.72,(186,245,144),2)
  f=f'frames/{tag}_{ticks}_{i}.jpg';cv2.imwrite(str(here/f),im);files.append(f)
 title=f"Isaac Sim   ·   {batch+1}/20    |    화면  {conditions[pair[0]]}    ·    동시 실행  {conditions[pair[1]]}"
 score='    '.join(f"{m}  {sum(r['success'] for r in results if r['method']==m)}/{len(results)//4}" for m in methods)
 info=dict(msg=title,foot=f'완료 {len(results)} / 160판    ·    '+score,p=len(results)/160,files=files)
 save(here/'status.json',info)
 with (here/'frames.jsonl').open('a') as f:f.write(json.dumps(info)+'\n')
(here/'frames').mkdir(exist_ok=True)
results=[]
for batch,(idx,pair) in enumerate(batches):
 tag=f'B{batch:02}';mark=here/(tag+'.json')
 if mark.exists():results.extend(json.loads(mark.read_text()));continue
 jobs=[];c=cases[idx]
 for j,reg in enumerate(pair):
  shift=(idx+j)%4
  for m in methods[shift:]+methods[:shift]:
   out=here/f'{tag}_{reg}_{m}'
   if out.exists():out.rename(here/f'partial_{out.name}_{time.time_ns()}')
   jobs.append((reg,m,out))
 t0=time.monotonic()
 world.stop();world.reset()
 rendered=0;ticks=0
 lanes=[episode(i,d,c['ids'],m,False,len(c['ids']),c['seed']) for i,(_,m,d) in enumerate(jobs)]
 while True:
  names=[next(g,None) for g in lanes]
  if not any(names):break
  world.step(render=False);rendered=0;ticks+=1
  if ticks==80 or ticks%430==0:frame()
 rows=[dict(grade(d),condition=reg,case=idx) for reg,m,d in jobs]
 save(mark,rows);results.extend(rows)
 print('BATCH',tag,round(time.monotonic()-t0,1),sum(r['success'] for r in rows),flush=True)
 if all(r['error'] for r in rows):raise RuntimeError('batch failure')
print('FINISHED',flush=True)
