from pathlib import Path
import json,math,csv,statistics as st
h=Path(__file__).resolve().parent
truth=json.loads((h.parent/'Phase1/data/truth.json').read_text())[27:54]
boxes=json.loads((h/'boxes.json').read_text())
rows=[]
for i,g in enumerate(truth,1):
 d=h/'runs'/f'{i:02}'
 c,r,t=[json.loads((d/f'{key}.json').read_text()) for key in ['config','result','trace']]
 b=boxes[i-1];box=b['xy']
 init=json.loads((h/'initial'/f'{i:02}'/'measured.json').read_text())
 pos=lambda a:a['objects'][0][:3]
 last=t[-120:]
 carry=[a for a in t if a['phase']=='carry']
 raised=min((a['bottom']+.018168829 for a in carry),default=0)
 ok=raised>.07 and len(last)==120 and all(a['phase']=='settle' and a['margin']>0 and abs(a['bottom']+.015168829)<.003 and a['speed']<.01 and a['spin']<.15 for a in last) and r['success']
 rows.append([i,int(ok),g['size']*1000,c['size']*1000,math.dist(c['xy'],g['center'][:2])*1000,abs((c['yaw']-g['yaw']+45)%90-45),r['lift_m']*1000,raised*1000,math.dist(pos(t[-1])[:2],box)*1000,t[-1]['margin']*1000,abs(pos(t[60])[2]-g['center'][2])*1000,math.dist(box,c['box'])*1000,abs((b['angle']-c['tray_angle']+90)%180-90),max(abs(a-bb)*1000 for a,bb in zip(b['dims'],c['edges']+[c['rim']-c['table']])),math.dist(box,init['box'])*1000,*[v*1000 for v in box+b['dims']],b['angle'],b['name']])
with open(h/'results.csv','w',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow('회차 성공 실제변mm 추정변mm 평면오차mm 각도오차deg 인양mm 운반최소높이mm 상자중심거리mm 벽여유mm 초기높이오차mm 상자인식XY오차mm 상자인식각도오차deg 최대치수오차mm 개선전XY오차mm 상자Xmm 상자Ymm 긴변mm 짧은변mm 높이mm 상자방향deg 상자색'.split())
 w.writerows(rows)
for col in list(zip(*rows))[:-1]:print(*(round(v,4) for v in [min(col),st.mean(col),max(col)]))
print('success',sum(row[1] for row in rows))
