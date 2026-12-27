import csv,json
from pathlib import Path
rows=list(csv.DictReader(open('metrics.csv')))
frames=[json.loads(r) for r in open('frames.jsonl')]
for a in frames:a['msg']=a['msg'].replace('/6 ','/7 ')
assert all(Path(f).is_file() for a in frames for f in a['files'])
charts=json.load(open('curves.json'))
labels=dict(Flow='접근·복귀 완화',SoftReturn='완만한 복귀',Base='기존 SAC',Blend='경로 연결',Ruckig='Ruckig',Async='비동기 보정',Combo='세 방식 조합',BaseRepeat='기준 재실행')
table=''
for row in rows:
 table+=f"""<tr><th>{labels[row['mode']]}</th><td>{row['placed']}/{row['n']}</td>"""+''.join(f'<td>{float(row[k]):.3f}</td>' for k in ['seconds','slow','jerk_rms','jerk_all','max_track','mm'])+'</tr>'
html="""<!doctype html><html lang=ko><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>PiPER · 동작 비교</title><style>
body{margin:30px auto;max-width:1120px;padding:0 4%;background:#101d2c;color:#f4f8ff;font:16px/1.6 system-ui}b,a{color:#84e4cd}p{color:#becbda}h1{margin:5px 0}section{display:grid;grid-template-columns:1fr 1fr;gap:5px}img,svg,input{width:100%}input{accent-color:#88e1bc}button,select{cursor:pointer;padding:9px 14px;border-radius:6px;border:0;background:#a0e8d7;color:#0b1a2c;font-weight:bold}table{width:100%;font-variant-numeric:tabular-nums;text-align:right;font-size:14px;border-collapse:collapse;white-space:nowrap}td,th{padding:8px 5px;border-bottom:1px solid #35465d}th:first-child{text-align:left}tr:nth-child(7){border-bottom:3px solid #74dec4}article{overflow:auto}svg{background:#192d40;border-radius:10px}text{font-size:14px;fill:#deeff9}</style>
<b>PiPER　/　ISAAC SIM　/　SAC</b><h1>집기 직전의 멈춤 줄이기</h1>
<p>같은 배치에서 진행한 시뮬레이션이다. 위쪽은 가상 팔, 아래쪽은 각 손목 카메라다. 일정한 간격으로 발췌한 화면이라 실제 속도와 다르다.</p>
<div id=msg></div><section><img><img><img><img></section><input type=range id=pos min=0 value=0>
<button id=play>재생</button> <select id=choose></select>
<h2>접근 전후의 관절 속도</h2><p>첫 큐브에 접근하기 전후 1초씩을 비교한다. 세로축은 여섯 관절의 속도 벡터 크기(rad/s)다. 중앙의 점선은 접근 단계 시작이다.</p>
<svg viewBox="0 0 940 290" id=plot></svg>
<div id=legend></div>
<h2>안착과 동작 지표</h2><article><table><tr><th>방식</th><th>안착</th><th>총 시간 s</th><th>저속 s</th><th>전환 저크</th><th>전체 저크</th><th>최대 추종차 °</th><th>파지차 mm</th></tr>TABLE</table></article>
<p>저속은 위 구간에서 0.02 rad/s 미만인 평균 시간이다. 저크는 관절 위치를 15틱, 4차 다항식으로 필터링해 계산한 RMS 값(rad/s³)이다. 총 시간은 물리 시계 기준이며 계산 대기는 제외된다. 센서 지연은 비동기 방식에서만 100ms를 가정했다. 실물 속도는 아직 검증하지 않았다.</p>
<a href="metrics.csv">상세 지표</a>　<a href="README.md">실험 기록</a>
<script>
const frames=FRAMES,chart=CHART,keys=KEYS,labels=LABELS,pos=document.querySelector('#pos'),choose=document.querySelector('#choose'),imgs=document.querySelectorAll('img'),btn=document.querySelector('#play')
pos.max=frames.length-1;let timer
function show(i){pos.value=i;let o=frames[i];choose.value=String(frames.findIndex(x=>x.msg===o.msg));imgs.forEach((im,k)=>im.src=o.files[k]);document.querySelector('#msg').textContent=o.msg+'　·　'+(i+1)+' / '+frames.length;draw()}
function plot(n){let colors=['#fef2c1','#73e9c0','#fb8883','#7daaff','#ed9bf8','#fcb870','#d5ff88'];let curves=keys.filter(k=>k.n==n && k.mode!='BaseRepeat' && chart[k.name].length)
let mx=Math.max(.1,...curves.flatMap(k=>chart[k.name][0]));let s='<path d="M490 16V250" stroke="#90a8c6" stroke-dasharray="4 6"/>'
for(let i=0;i<5;i++){let y=250-i*55;s+='<path d="M60 '+y+'H920" stroke="#375069"/><text x="10" y="'+(y+4)+'">'+(mx*i/4).toFixed(2)+'</text>'}
s+='<text x="60" y="275">−1초</text><text x="480" y="275">0</text><text x="880" y="275">+1초</text>'
curves.forEach((k,j)=>s+='<polyline fill="none" stroke="'+colors[j]+'" stroke-width="2.8" points="'+chart[k.name][0].map((v,i)=>(60+i*860/240)+','+(250-v*220/mx)).join(' ')+'"/>')
document.querySelector('#plot').innerHTML=s;document.querySelector('#legend').innerHTML=curves.map((k,j)=>'<span style="color:'+colors[j]+'">● '+labels[k.mode]+'</span>').join('　　 ')}
let seen=new Set();frames.forEach((r,i)=>{if(!seen.has(r.msg)){seen.add(r.msg);let opt=new Option(r.msg.replace('PiPER   ·   Isaac Sim   |   ',''),i);choose.add(opt)}})
choose.onchange=()=>show(+choose.value);pos.oninput=()=>show(+pos.value)
btn.onclick=()=>{if(timer){clearInterval(timer);timer=null;btn.textContent='재생'}else{timer=setInterval(()=>show((+pos.value+1)%frames.length),530);btn.textContent='멈춤'}}
const draw=()=>plot(frames[+pos.value].msg.includes('4개')?4:1)
choose.addEventListener('change',draw);pos.addEventListener('input',draw);show(frames.findIndex(o=>o.msg.includes("4개"))>=0?frames.findIndex(o=>o.msg.includes("4개")):0)
</script></html>"""
for k,v in [('TABLE',table),('FRAMES',json.dumps(frames)),('CHART',json.dumps(charts)),('KEYS',json.dumps(rows)),('LABELS',json.dumps(labels))]:html=html.replace(k,v)
Path('index.html').write_text(html)
print('replay',len(frames))
if Path('complete').exists():
 info=frames[-1].copy()
 info.update(msg='검증 완료   ·   Isaac Sim 저장 화면   |   '+str(len(rows))+'회',p=1.,foot='상세 결과와 재생은 이 실험 폴더의 index.html에서 확인할 수 있습니다.')
 Path('status.json').write_text(json.dumps(info))
