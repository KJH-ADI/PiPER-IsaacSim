from pathlib import Path
import numpy as np,json,csv
h=Path(__file__).resolve().parent
gt=json.loads((h/'data/truth.json').read_text());pred=json.loads((h/'predictions.json').read_text())
with open(h/'results.csv','w') as f:
 w=csv.writer(f);w.writerow(['id','condition','method','present','detected','3d_mm','edge_mm','yaw_deg','pass'])
 for j,cond in enumerate(['clean','noise']):
  for k,name in enumerate(['color','depth','fusion','depth_height']):
   err=[];failed=[];fp=0
   for i,(g,p) in enumerate(zip(gt,pred,strict=True)):
    r=p[j][k];e=['']*3;good=False
    if g and r:
     e=[1000*np.linalg.norm(np.subtract(g['center'],r['center'])),1000*abs(g['size']-r['size']),abs((g['yaw']-r['yaw']+45)%90-45)]
     err.append(e);good=all(np.array(e)<=[3,2,5])
    if g and not good:failed.append(i+1)
    if not g and r:fp+=1
    w.writerow([i+1,cond,name,int(bool(g)),int(bool(r)),*e,int(good)])
   print(cond,name,len(err),'FP',fp,'avg',np.mean(err,0).round(4),'max',np.max(err,0).round(3),'miss or bad',failed)
