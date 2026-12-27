import csv,json,time,sys
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
from league_score import grade
from collections import Counter
schedule=json.load(open('schedule.json'))
def measure(d,i):
 r=json.load(open(d/'result.json'))
 assert r['case']==schedule[i]
 g=grade(d);m=np.load(d/'motion.npz')
 q=m['q'][:,:6];target=m['target'];ph=m['phase'];fil=m['filtered']
 assert np.isfinite(q).all() and np.isfinite(fil).all() and len(q)==len(target)
 tt=r['case']['ticks'];alpha=1-np.exp(-1/(120*r['case']['tau']))
 assert np.allclose(fil[tt:],fil[tt-1:-1]+alpha*(target[:-tt]+np.deg2rad(r['case']['bias'])-fil[tt-1:-1]))
 sp=np.linalg.norm(np.gradient(q,axis=0)*120,axis=1)
 jerk=savgol_filter(q,15,4,deriv=3,delta=1/120,axis=0)
 low=[];jr=[];peak=[]
 for start in np.where((ph=='approach')&(np.roll(ph,1)!='approach'))[0]:
  if start+120>len(q):continue
  w=slice(start-120,start+120)
  low.append((sp[w]<.02).sum()/120)
  jr.append(np.sqrt(np.mean(jerk[w]**2)))
  peak.append(np.max(abs(jerk[w])))
 av=lambda a:float(np.mean(a)) if len(a) else ''
 b=json.load(open(d/'box.json')) if (d/'box.json').exists() else None
 e=np.linalg.norm(np.array([b['x'],b['y']])-np.array(r['box']['xy'])*1000) if b else ''
 measured=np.rad2deg(q-target)
 stamps=[u for a in r['picks'] for u in a['updates']]
 if g['success']:assert len(stamps)==3*g['n']
 assert all(u['ready'] and u['applied']==u['frame'] for u in stamps)
 return dict(pair=i,mode=r['mode'],n=g['n'],success=g['success'],stable=g['stable'],lift=g['lift'],seconds=r['seconds'],low=av(low),jerk=av(jr),peak=av(peak),total_jerk=np.sqrt(np.mean(jerk**2)),max_tracking=np.max(abs(measured)),rms_tracking=np.sqrt(np.mean(measured**2)),post_filter_rms=np.sqrt(np.mean(np.rad2deg(q-fil)**2)),box_mm=e,pick_mm=av(g['mm']),error=g['error'] or ('settle' if not g['success'] else ''),lag_ms=tt*1000/120,tau_ms=r['case']['tau']*1000,x_mm=r['case']['shift'][0]*1000,y_mm=r['case']['shift'][1]*1000)
def store(rows):
 with open('tmp.csv','w') as f:
  w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
 Path('tmp.csv').replace('results.csv')
 pairs=list(zip(rows[::2],rows[1::2]))
 ok=[(a,b) for a,b in pairs if a['success'] and b['success']]
 text=['# PiPER 병렬 비교',f'완료 {len(rows)}/162회. 두 방식 모두 완주한 {len(ok)}쌍에서 시간과 동작을 비교했다.','', '|방식|완주|최종 안정|판당 시간 s|파지 전후 저속 s|전환 저크|전체 저크|추종 RMS °|','|---|---|---|---|---|---|---|---|']
 for i,m in enumerate(['Blend','SoftReturn']):
  ro=rows[i::2]
  vals=[np.mean([p[i][k] for p in ok]) for k in ('seconds','low','jerk','total_jerk','rms_tracking')] if ok else [0]*5
  text+=['|'+m+f'|{sum(x["success"] for x in ro)}/{len(ro)}|{sum(x["stable"] for x in ro)}/{sum(x["n"] for x in ro)}|'+''.join(f'{v:.3f}|' for v in vals)]
 if ok:
  delta=np.array([a['seconds']-b['seconds'] for a,b in ok])
  text+=['',f'복귀 완화 시 평균 단축 {delta.mean():.3f}초, 중앙값 {np.median(delta):.3f}초.']
 text+=['','|조건|배치 수|Blend 완주|SoftReturn 완주|','|---|---|---|---|']
 for k,vs in [('n',range(1,10)),('tau_ms',[20,40,60])]:
  for v in vs:
   s=[p for p in pairs if p[0][k]==v]
   if s:text.append(f'|{v}'+('개' if k=='n' else ' ms 응답')+f'|{len(s)}|'+''.join(str(sum(p[i]['success'] for p in s))+'|' for i in range(2)))
 for i in range(2):
  text+=['',rows[i]['mode']+' 실패 '+str(dict(Counter(r['error'] for r in rows[i::2] if r['error'])))]
 Path('stats.tmp').write_text('\n'.join(text)+'\n');Path('stats.tmp').replace('stats.md')
rows=[]
for i in range(len(schedule)):
 while not Path(f'run{i:03d}.json').exists():
  if '--live' not in sys.argv:sys.exit()
  time.sleep(3)
 rows.extend([measure(Path(f'run{i:03d}_{m}'),i) for m in ['Blend','SoftReturn']])
 store(rows)
