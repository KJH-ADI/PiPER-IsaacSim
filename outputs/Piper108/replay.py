import csv,json,re
from pathlib import Path
from collections import Counter
runs=list(csv.DictReader(open('results.csv')))
s=json.load(open('schedule.json'))
audit=list(csv.DictReader(open('audit.csv')))
assert len(s)*2==len(runs)==len(audit)==162
assert len(set(c['seed'] for c in s))==81
assert Counter(len(c['ids']) for c in s)=={i:9 for i in range(1,10)}
frames=[{} for _ in s]
for line in open('frames.jsonl'):
 row=json.loads(line)
 i,t=map(int,re.search('run(\\d+)_(\\d+)_',row['files'][0]).groups())
 if i>=81:continue
 frames[i][t]=row['files']
items=[]
for i,c in enumerate(s):
 a,b=runs[i*2:i*2+2];q,w=audit[i*2:i*2+2]
 for k,r in enumerate([a,b]):
  assert int(r['pair'])==i and r['mode']==['Blend','SoftReturn'][k]
  assert audit[i*2+k]['name']==f"run{i:03d}_{r['mode']}"
  assert int(r['n'])==len(c['ids'])
 imgs=[v for _,v in sorted(frames[i].items())]
 assert len(imgs)>1 and all(Path(f).exists() for v in imgs for f in v)
 text=f"{i+1:02d}　큐브 {a['n']}개　·　안정 {a['stable']} / {b['stable']}"
 info=f"상자 이동 {float(a['x_mm']):+.1f}, {float(a['y_mm']):+.1f} mm　 ·　가정 지연 {float(a['lag_ms']):.1f} ms　 ·　응답 {a['tau_ms']} ms"
 items.append([text,info,imgs])
html='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PiPER | 81쌍 검증</title>
<style>body{max-width:1100px;background:#101b29;color:white;margin:24px auto;padding:0 3%;font:16px/1.6 system-ui}a,b{color:#6ce5c7}section{display:grid;grid-template-columns:1fr 1fr;gap:5px;text-align:center}img,input{width:100%}button,select{background:#243b54;color:white;padding:9px;border:1px solid #528098;border-radius:7px;font:inherit}p{color:#b5c9d8}h1{margin:0}pre{overflow:auto}</style>
<b>PiPER　 /　 ISAAC SIM　 /　 SAC 고정</b><h1>왼팔 동작 비교 · 81쌍</h1>
<p>위는 전체 작업대, 아래는 손목 영상입니다. 발췌 화면의 재생 속도와 실제 동작 시간은 다릅니다.</p>
<select></select> <button>재생</button><p id="meta"></p><section><b>경로 연결</b><b>완만한 복귀</b><img><img><img><img></section><input type="range" min="0"><a href="stats.md">결과 요약</a>　<a href="results.csv">판별 기록</a>　<a href="audit.csv">안착 분석</a>
<script>
const data=DATA,sel=document.querySelector('select'),slider=document.querySelector('input'),btn=document.querySelector('button')
let timer=null
data.forEach(([name],i)=>sel.add(new Option(name,i)))
function show(){let [n,info,files]=data[+sel.value];slider.max=files.length-1;document.querySelector('#meta').textContent=info+'　 ·　'+(+slider.value+1)+' / '+files.length;document.querySelectorAll('img').forEach((im,i)=>im.src=files[+slider.value][i])}
sel.onchange=()=>{slider.value=0;show()};slider.oninput=show
btn.onclick=()=>{if(timer){clearInterval(timer);timer=null;btn.textContent='재생'}else{timer=setInterval(()=>{slider.value=(+slider.value+1)%(+slider.max+1);show()},440);btn.textContent='멈춤'}}
sel.value=0;sel.onchange()
</script></html>'''
Path('index.html').write_text(html.replace('DATA',json.dumps(items,ensure_ascii=False)))
print('verified',len(items),sum(len(x[2]) for x in items))
for k in [0,1]:
 sub=audit[k::2];print(k,{key:sum(int(r[key] or 0) for r in sub) for key in ['n','lift','geometry','final','stable','xy','height','linear','angular']})
print('paired',Counter((r['success'],t['success']) for r,t in zip(runs[::2],runs[1::2])))
