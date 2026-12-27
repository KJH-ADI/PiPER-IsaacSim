from pathlib import Path
import csv,json,numpy as np
from scipy.signal import savgol_filter
from league_score import grade
import plan
def measure(d):
 row=grade(d);r=json.loads((d/'result.json').read_text());p=r['picks']
 m=np.load(d/'motion.npz')
 q=m['q'];x=m['target'];phase=m['phase'];v=m['velocity']
 starts=np.flatnonzero((phase=='approach') & (np.roll(phase,1)!='approach'))
 jerk=savgol_filter(q[:,:6],15,4,deriv=3,delta=1/120,axis=0)
 speed=np.linalg.norm(np.gradient(q[:,:6],axis=0)*120,axis=1)
 low=[];peak=[];rms=[];curves=[]
 for i in starts:
  w=slice(i-120,i+120)
  low.append((speed[w]<.02).sum()/120)
  peak.append(np.abs(jerk[w]).max())
  rms.append(np.sqrt(np.mean(jerk[w]**2)))
  curves.append(speed[w].round(5).tolist())
 close=np.where(np.isin(phase,['lower','open','approach','grasp','lift','retract']))[0]
 mint=min((plan.geom.vertices(q[j,:6],q[j,6:])[:,2].min()+.01816882938829686 for j in close[::5]),default=np.nan)
 stamps=[u for a in p for u in a['updates']]
 lag=12 if r['mode'] in ['Combo','Async'] else 0
 assert all(u['applied']-u['frame']==lag for u in stamps)
 assert np.all(np.isfinite(q)) and np.isfinite(v).all()
 if not row['error']:assert len(p)==len(r['slots']) and len(stamps)==3*len(p)
 track=np.degrees(q[:,:6]-x)
 return dict(name=d.name,mode=r['mode'],n=row['n'],placed=row['stable'],success=row['success'],seconds=r['seconds'],slow=float(np.mean(low)),peak=float(np.mean(peak)),jerk_rms=float(np.mean(rms)),jerk_all=float(np.sqrt(np.mean(jerk**2))),track_rms=float(np.sqrt(np.mean(track**2))),max_track=float(abs(track).max()),max_v=float(abs(v).max()),min_table_mm=mint*1000,mm=float(np.mean(row['mm'])),frames=len(stamps),late=sum(not u['ready'] for u in stamps),error=row['error']),curves
if __name__=='__main__':
 rows=[];curves={}
 for f in sorted(Path().glob('run*_*/result.json')):
  r,c=measure(f.parent);rows.append(r);curves[r['name']]=c
  print(r['name'],' '.join(k+'='+str(round(r[k],3)) for k in ('placed','seconds','slow','peak','jerk_rms','jerk_all','max_track','max_v','min_table_mm','late')),r['error'])
 if rows:
  with open('metrics.csv','w') as f:
   w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
  Path('curves.json').write_text(json.dumps(curves))
