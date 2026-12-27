from pathlib import Path
def edit(f,*pairs):
 s=Path(f).read_text()
 for a,b in pairs:
  assert a in s,a
  s=s.replace(a,b)
 Path(f).write_text(s)
edit('livecore.py',('result=dict(slots','result=dict(case=case,box=box,slots'),('orientation=np.array([1.,0,0,0])','orientation=R.from_euler("z",case["angles"][j] if j<len(ids) else 0,degrees=True).as_quat()[[3,0,1,2]]'),(' def step(name,q,w=0,v=np.zeros(6)):', ''' from collections import deque
 bias=np.deg2rad(case['bias']);alpha=1-np.exp(-1/(120*case['tau']))
 filt=a.copy();vf=np.zeros(6);applied=[]
 queue=deque([(a.copy(),np.zeros(6),0)]*case['ticks'])
 def step(name,q,w=0,v=np.zeros(6)):'''),('cmd(q,w,v);yield name;', '''queue.append((q,v,w))
  delayed,speed,gap=queue.popleft()
  filt[:]+=alpha*(np.asarray(delayed)+bias-filt)
  vf[:]+=alpha*(np.asarray(speed)-vf)
  applied.append(filt.copy())
  cmd(filt,gap,vf);yield name;'''),('q=qs,target=targets','q=qs,filtered=applied,target=targets'),('render(6)','render(4)'))
edit('league_score.py',('def inside(states):','def inside(states,box):'),("inside(z[120*j:120*j+120])","inside(z[120*j:120*j+120],r['box'])"),("inside(np.array([r['final']]))","inside(np.array([r['final']]),r['box'])"),("inside(z[120*(len(ok)-1):120*len(ok)])","inside(z[120*(len(ok)-1):120*len(ok)],r['box'])"))
edit('parallel_sim.py',('try:\n exec((here/"experiment.py").read_text())','''try:
 for _ in range(120):
  if (here/'go').exists():break
  time.sleep(1)
 exec((here/"experiment.py").read_text())'''))
