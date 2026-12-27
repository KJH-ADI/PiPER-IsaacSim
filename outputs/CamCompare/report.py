import json,csv
from pathlib import Path
data=[]
for line in Path('frames.jsonl').read_text().splitlines():
 r=json.loads(line)
 assert len(r['files'])==4 and all(Path(p).is_file() for p in r['files'])
 data.append(r)
C=['Clean','Depth','Initial','Persistent'];labels=['추가 오차 없음','깊이 흔들림·누락','초기 어긋남 추가','지속 어긋남 추가']
M=['Geo','Servo','PPO','SAC']
rows=list(csv.DictReader(open('summary.csv')))
t=''
for c,label in zip(C,labels):
 group={r['method']:r for r in rows if r['condition']==c}
 if len(group)<4:continue
 best=min(M,key=lambda m:float(group[m]['mm']))
 t+=f'<tr><th>{label}</th>'
 for m in M:
  a=group[m]
  t+=f'<td class="{"best" if m==best else ""}">{float(a["mm"]):.3f} mm<br><small>{a["success"]}/{a["trials"]}판</small></td>'
 t+='</tr>'
done=sum(int(r['trials']) for r in rows)
html="""<!doctype html><html lang=ko><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Isaac Sim · 카메라 오차 실험</title>
<style>body{margin:25px auto;max-width:1100px;padding:0 3%;background:#101c29;color:#fcfcfc;font:16px/1.6 system-ui}b,.best{color:#6fe0c3}table{border-collapse:collapse;width:100%;font:clamp(12px,1.6vw,16px)/1.65 system-ui;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:8px 3px;border-bottom:1px solid #345}th:first-child{text-align:left}small,p{color:#becfdc}section{display:grid;grid-template-columns:1fr 1fr;gap:4px}img,input{width:100%}input{accent-color:#6fe0c3}button{background:#90ebcb;border:0;padding:8px 14px;border-radius:5px;cursor:pointer}h1{font-size:clamp(22px,3vw,32px)}a{color:#a5ccef}</style>
<b>PiPER　 /　 ISAAC SIM　 /　 DONE판 검증</b>
<h1>카메라 오차에 따른 파지 직전 수평 오차</h1>
<table><tr><th>조건</th><th>기하학</th><th>비주얼 서보</th><th>잔차 PPO</th><th>잔차 SAC</th></tr>TABLE</table>
<p>위 숫자는 같은 큐브를 집기 직전 그리퍼 중심과 실제 중심의 평균 수평 거리다. 아래는 배치된 큐브가 모두 안정적으로 들어간 판수다. 각 조건에서 가장 작은 평균 오차를 초록색으로 표시했다.</p>
<h2>네 방식 동시 재생</h2><div id=desc></div>
<section><img><img><img><img></section><input type=range min=0 value=0 id=pos>
<button id=play>재생</button> <button id=clean>추가 오차 없음</button> <button id=depth>깊이 오차</button> <button id=initial>초기 어긋남</button> <button id=bias>지속 어긋남</button>
<p>각 화면 상단의 Geo는 기하학 제어, Servo는 비주얼 서보다. 작업대 순서는 실험마다 바뀐다. 각 묶음의 여덟 팔 중 네 팔을 일정 간격으로 저장한 기록이다.</p>
<p>실제 D435 정지 영상에서 측정한 약 0.56 mm의 깊이 흔들림과 누락 패턴을 모사했다. 마지막 두 조건은 깊이 오차에 실물 접근 기록 5건에서 얻은 위치 차이를 더한 가설 실험이다. 동일한 오차가 지속되는지는 실물에서 확인되지 않았다.</p>
<a href="summary.csv">조건별 통계</a>　<a href="paired.csv">큐브별 비교</a>　<a href="trials.csv">판별 결과</a>
<script>const data=DATA,slider=document.querySelector('#pos'),imgs=document.querySelectorAll('img'),btn=document.querySelector('#play');slider.max=data.length-1;let timer=null
function show(i){if(i<0)return;slider.value=i;let a=data[i];imgs.forEach((im,k)=>im.src=a.files[k]);document.querySelector('#desc').textContent=a.msg.split('동시 실행')[0]+' '+(i+1)+' / '+data.length}
slider.oninput=()=>show(+slider.value);btn.onclick=()=>{if(timer){clearInterval(timer);timer=null;btn.textContent='재생'}else{timer=setInterval(()=>show((+slider.value+1)%data.length),650);btn.textContent='멈춤'}}
;['clean','depth','initial','bias'].forEach((id,j)=>document.querySelector('#'+id).onclick=()=>show(data.findIndex(r=>r.msg.split('동시 실행')[0].includes(['추가 오차 없음','흔들림','초기','지속'][j]))));show(0)</script></html>"""
Path('index.html').write_text(html.replace('TABLE',t).replace('DONE',str(done)).replace('DATA',json.dumps(data,ensure_ascii=False)))
print('frames',len(data))
