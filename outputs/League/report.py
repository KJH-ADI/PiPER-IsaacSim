from pathlib import Path
import json,datetime,statistics
def read(p):return json.loads(Path(p).read_text())
rows=[r for f in sorted(Path('.').glob('E??.json')) for r in read(f)]
models=['PPO','SAC','Mix']
results=""
for m in models:
 rr=[r for r in rows if r['method']==m]
 if not rr:continue
 vs=[mm for r in rr for mm in r['mm']]
 results+=f"""<tr><th>{m}</th><td>{sum(r['success'] for r in rr)} / {len(rr)}</td><td>{sum(r['stable'] for r in rr)} / {sum(r['n'] for r in rr)}</td><td>{statistics.mean(vs):.3f} mm</td><td>{sum(bool(r['error']) for r in rr)}</td></tr>"""
records=[]
for line in Path('frames.jsonl').read_text().splitlines():
 r=json.loads(line);files=r['files']
 for i,p in enumerate(files):
  if Path(p).is_absolute():files[i]=str(Path(p).relative_to(Path.cwd()))
 if all(Path(p).exists() for p in files):records.append([files,r['msg'],r['foot']])
winner=read('rank.json')[0]['method'] if Path('rank.json').exists() else '검증 중'
s="""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Isaac Lab · PPO / SAC / Mix</title>
<style>body{background:#0e1c29;color:#f1fafb;max-width:1100px;margin:28px auto;padding:0 4%;font:16px/1.6 system-ui}h1{font-size:clamp(20px,3vw,36px);margin:8px 0}th,b{color:#84edd5}table{width:100%;font-size:clamp(12px,2vw,16px);text-align:center;font-variant-numeric:tabular-nums;border-collapse:collapse}td,th{border-bottom:1px solid #33495b;padding:8px 2px}p{color:#cad9df}section{display:grid;grid-template-columns:1fr 1fr;gap:5px}img{width:100%;aspect-ratio:16/9}input{width:100%;accent-color:#75e5cd}button{color:#0e1c29;background:#83e9d3;border:0;border-radius:6px;padding:9px 16px;font-weight:bold;cursor:pointer}a{color:#7befdc}</style>
<b>ISAAC LAB　 /　 PiPER　 /　 SIMULATION ONLY</b>
<h1>큐브 1~9개 연속 운반 · WIN</h1>
<table><tr><th>모델</th><th>전체 성공</th><th>안정 안착</th><th>파지 직전 오차</th><th>중단</th></tr>RESULTS</table>
<p>세 후보가 동일한 54개 조건을 한 번씩 수행한다. 모두 들어 올리고 마지막 1초와 종료 시점에 전부 안정적으로 남아야 한 판 성공이다. 접근을 완료한 파지의 평균 XY 오차는 보조 지표다.</p>
<h2>시뮬레이션 다시 보기</h2>
<div id="title"></div><section><img><img><img><img></section>
<input type=range min=0 id=pos value=0>
<button id=play>재생</button> <button id=train>학습</button> <button id=test>검증</button> <button id=crowd>큐브 9개</button>
<p id="note"></p>
<p>각 작업대의 수량은 시작 기준이다. 오른쪽 아래는 첫 작업대의 손목 RGB-D 관측이고 십자 표시는 낙하 목표다. 시뮬레이션에서 일정 간격으로 발췌한 장면이라 실제 시간과 다르다.</p>
<h2>수량별 전체 성공 횟수</h2><table>DETAIL</table>
<p>PPO와 SAC는 1~9개 장면에서 첫 파지의 XY 보정만 각각 36회 추가 학습했다. Mix는 두 보정의 평균을 쓰고 차이가 0.25mm를 넘으면 보정을 줄인다. 세 후보가 쓰는 상자 인식과 빈 공간 선택, 집는 순서는 동일하다.</p>
<p>선정 순서는 전체 성공 판수, 안정 안착 수, 평균 XY 오차다. 이 결과는 시뮬레이션 후보 선정용이며 실물 성능을 보장하지 않는다. <a href="validation.csv">판별 검증 기록</a></p>
<script>const a=DATA,slider=document.querySelector('#pos'),imgs=document.querySelectorAll('img'),play=document.querySelector('#play');slider.max=a.length-1;let timer=null
function show(n){if(n<0)return;slider.value=n;let [files,msg,note]=a[n];imgs.forEach((v,i)=>v.src=files[i]);document.querySelector('#title').textContent=msg;document.querySelector('#note').textContent=note+'　·　'+(n+1)+' / '+a.length}
slider.oninput=()=>show(+slider.value);play.onclick=()=>{if(timer){clearInterval(timer);timer=null;play.textContent='재생'}else{timer=setInterval(()=>show((+slider.value+1)%a.length),500);play.textContent='멈춤'}}
document.querySelector('#train').onclick=()=>show(0);document.querySelector('#test').onclick=()=>show(a.findIndex(z=>z[0][0].includes('frames/E')));document.querySelector('#crowd').onclick=()=>show(a.findIndex(z=>z[0][0].includes('frames/CROWD_')));show(0)</script></html>"""
detail='<tr><th>초기 수량</th>'+''.join(f'<th>{i}개</th>' for i in range(1,10))+'</tr>'
for m in models:
 detail+='<tr><th>'+m+'</th>'
 for n in range(1,10):
  group=[r for r in rows if r['method']==m and r['n']==n]
  detail+=f"<td>{sum(r['success'] for r in group)}/{len(group)}</td>"
 detail+='</tr>'
c=next((r['run'][:3] for r in rows if r['n']==9),'NOTYET')
s=s.replace('CROWD',c).replace('WIN',winner).replace('RESULTS',results).replace('DETAIL',detail).replace('DATA',json.dumps(records,ensure_ascii=False))
Path('index.html').write_text(s)
print('frames',len(records),'scenes',len(rows))
