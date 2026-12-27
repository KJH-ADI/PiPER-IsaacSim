import csv,json,numpy as np,base64
from pathlib import Path
rows=list(csv.DictReader(open('results.csv')))
assert len(rows)==36
names=dict(geo='기하학',servo='비주얼 서보',ppo='서보 + PPO',sac='서보 + SAC')
keys=['target_mm','tcp_mm','final_mm']
methods={k:[r for r in rows if r['method']==k] for k in names}
def avg(k,v):
 return np.mean([float(r[v]) for r in methods[k]])
def pairs(k,v):
 return np.array([float(s[v])-float(r[v]) for s,r in zip(methods['servo'],methods[k])])
stats=[]
for k in names:
 print(k, [avg(k,v) for v in keys])
 for v in keys:
  d=pairs(k,v)
  stats.append(dict(method=k,metric=v,mean_mm=avg(k,v),better_than_servo=int(sum(d>0)),reduction_pct=100*d.mean()/avg('servo',v)))
  print(v,round(stats[-1]['reduction_pct'],2),sum(d>0))
with open('metrics.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
def norm(r):
 return ''.join('<td>%.3f</td>'%float(r[v]) for v in keys)
def table(rr):
 return '<table><thead><tr><th>방식</th><th>성공</th><th>목표 오차</th><th>파지 직전 오차</th><th>배치 오차</th></tr></thead>'+''.join('<tr><td>'+names[k]+'</td><td>'+str(sum(int(r['success']) for r in rr if r['method']==k))+'/'+str(len(rr)//4)+'</td>'+norm({v:np.mean([float(r[v]) for r in rr if r['method']==k]) for v in keys})+'</tr>' for k in names)+'</table>'
s='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>Phase 4 · PiPER</title>
<style>body{margin:3em auto;background:#f3f6fa;color:#162d42;width:92%;max-width:1024px;font:16px/1.65 sans-serif}header{background:#15344b;color:white;padding:22px;border-radius:14px}h1{margin:0}small{color:#93f2da}table{width:100%;background:white;border-collapse:collapse}th,td{padding:10px;text-align:right;border-bottom:1px solid #ddd}th:first-child,td:first-child{text-align:left}img{width:100%}details{background:white;margin:8px 0;padding:11px}summary{cursor:pointer}th{color:#145f65}</style><header><small>PiPER　·　ISAAC SIM　·　PHASE 04</small><h1>잔차 강화학습 비교</h1>9개 새 배치 × 4개 방식　/　단위 mm　/　작을수록 정밀</header>
<h2>상자 이송 결과</h2>'''+table(rows)+'''<p>목표 오차는 명령한 XY 지점, 파지 직전 오차는 마지막 하강 시점의 그리퍼 기준점과 초기 큐브 중심 사이의 수평 거리입니다. 배치 오차는 정착한 큐브와 상자 중심 사이의 수평 거리입니다.</p>
<h2>학습 과정</h2><img src="data:image/png;base64,'''+base64.b64encode(Path('learning.png').read_bytes()).decode()+'''"><p>18개 기존 관측 기록을 반복 활용한 정렬 연습입니다. 각 24,576단계이며 실제 인양과 정착은 별도 PhysX 시험에서 평가했습니다. 학습 시드가 하나이고 방식별 시험이 9회여서 작은 차이는 재검증이 필요합니다.</p><h2>배치별 비교</h2>'''
for j in range(9):
 rr=rows[j*4:j*4+4];r=rr[0]
 assert len({q['slot'] for q in rr})==1
 s+=f"<details><summary>표식 {r['slot']}　·　회전 {float(r['yaw']):.1f}°</summary>"+table(rr)+'</details>'
Path('index.html').write_text(s+'</html>')
