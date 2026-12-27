import json,csv,shutil,hashlib
from pathlib import Path
from collections import Counter
s=json.load(open('rank.json'))
assert len(s)==3 and sum(r['scenes'] for r in s)==162
win=s[0]['method']
methods=['PPO','SAC'] if win=='Mix' else [win]
out=Path('selected');out.mkdir(exist_ok=True)
for name in methods:
 shutil.copyfile(name+'.pt',out/(name+'.pt'))
for f in ['learn.py','plan.py','free.py','livecore.py','experiment.py','protocol.txt']:
 shutil.copyfile(f,out/f)
cfg=dict(method=win,weights=[m+'.pt' for m in methods],sim_only=True,dt=1/120,updates=[0,48,88],servo_gain=.65,max_residual_mm=1,release_clearance_mm=4,comparison=s)
(out/'candidate.json').write_text(json.dumps(cfg,indent=2))
rows=list(csv.DictReader(open('validation.csv')))
def read(m):return sorted((r for r in rows if r['method']==m),key=lambda r:int(r['seq']))
best=read(win)
summ=[]
for v in s:
 m=v['method'];rr=read(m);pairs=Counter((int(x['success']),int(y['success'])) for x,y in zip(best,rr))
 print(m,pairs,sum(int(r['final']) for r in rr),sum(int(r['success']) for r in rr if int(r['n'])<7))
 summ.append(f"| {m} | {v['success']}/54 | {v['lift']}/270 | {v['stable']}/270 | {v['mm']:.3f} | {pairs[1,0]} | {pairs[0,1]} |")
Path('README.md').write_text(f"""# Isaac Lab 병렬 비교

[시뮬레이션 기록](index.html) · [판별 검증 CSV](validation.csv) · [선정 설정](selected/candidate.json)

**이번 시뮬레이션 후보는 {win}**. 미리 정한 우선순위는 전체 성공 판수, 안정 안착 수, 파지 직전 평균 XY 오차다. 아래 두 마지막 열은 같은 조건에서 각각 한쪽만 성공한 판수다. 이 자료로 모델을 골랐으므로 독립적인 최종 시험은 별도다.

| 모델 | 완주 | 인양 | 안정 안착 | 오차 mm | {win}만 성공 | 상대만 성공 |
|---|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(summ)+"""

## 해석과 재현

- 25mm 빨간 큐브, 3g, 정지 마찰 0.75, 고정 상자. 매번 9개 표식 중 중복 없이 선택한다. 실물 기록 5건으로 초기 오차를 모사했다. 같은 수량, 표식, 시드, 영상 노이즈 설정으로 비교했다. 검증용 시드는 학습과 분리했지만 수량이 9개면 표식 배치는 항상 같다.
- 학습은 8대에서 두 정책을 동시에, 검증은 9대에서 세 후보를 동시에 실행했다. GridMulti에서 동일한 예산으로 훈련한 기존 PPO와 SAC를 각각 36개 장면의 첫 큐브에 추가 학습했다. 각 모델은 접근 중 XY 잔차를 3회 출력한다. 4개 장면마다 갱신하고 총 9번 갱신했다. Mix는 두 보정값을 평균하고 차이가 0.25mm보다 크면 0.25mm를 차이로 나눈 만큼 줄였다. 세 후보 모두 같은 RGB-D 빈자리 선택과 기하 경로를 쓴다.
- 인양은 70mm 초과 상승이다. 마지막 놓기 직후 1초 동안과 종료 순간에 꼭짓점이 모두 상자 안에 있고 선속도 10mm/s, 각속도 0.15rad/s 미만이면 안정 안착이다. 전부 인양하고 안정 안착해야 한 판 성공이다. 마지막 순간에만 들어간 수는 CSV의 final에 별도 기록했다.
- selected는 시뮬레이션용 가중치와 제어 설정 사본이다. 이 폴더의 시뮬레이터 코드, 주변 폴더의 자산과 Isaac 설치가 필요하다. 실제 제어기에 바로 넣는 파일이 아니다. 제어 주기와 속도는 변경하지 않았다.
- League에서 /opt/isaacsim/current/python.sh audit_new.py 로 보상과 별개인 안정 판정, 검증 정책 출력, 가중치 변경, 짝지은 배치와 시드를 다시 확인한다. python3 report.py 는 저장된 화면을 재구성한다. split.json은 배치 목록, T00~T08은 학습, E00~E17은 평가 로그다.
""")
info=json.loads(Path('status.json').read_text())
info.update(msg=f"Isaac Sim   ·   검증 완료   162 / 162판   |   시뮬레이션 후보  {win}",p=1,foot='저장 화면    ·    '+'     '.join(f"{r['method']}   {r['success']}/54" for r in s))
Path('status.json').write_text(json.dumps(info))
