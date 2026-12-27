# PiPER-IsaacSim

**목표**　손목 RGB-D 카메라를 이용해 PiPER 왼팔이 여러 큐브를 집고 상자까지 연속으로 운반하는 과정을 검증한다.

|찾는 내용|시작점|
|---|---|
|현재 연구와 다음 실험|[연구 기록](docs/STATUS.md) · [실험 목록](docs/INDEX.md)|
|원래 연구 계획|[계획 PDF](outputs/PiPER_Research_Plan.pdf)|
|최근 두 방식 비교|[로컬 재생](outputs/Piper108/index.html) · [요약](outputs/Piper108/stats.md) · [조건](outputs/Piper108/README.md) · [개별 결과](outputs/Piper108/results.csv)|
|동작 후보 탐색|[첫 비교](outputs/PiperMotionStudy/README.md) · [재생](outputs/PiperMotionStudy/index.html)|
|기존 시뮬레이션 플랫폼|[실행 안내](outputs/adi_robot_learning/README.md)|
|원본 환경과 빈 작업대|[V1.0](outputs/V1.0/) · [Empty](outputs/Empty/) · [Observe](outputs/Observe/)|
|인식과 제어|[Phase 1](outputs/Phase1/) · [Phase 3](outputs/Phase3/) · [Phase 4](outputs/Phase4/) · [카메라 오차](outputs/CamCompare/)|
|기존 SAC와 실물 관측|[League](outputs/League/) · [실물 기록](outputs/StaticCal/) · [실물 오차](outputs/Real5Sim/)|
|이전 연구|[GR00T](archive/GR00T/outputs/) · [인수인계](PiPER-Handoff/)|
|백업 및 복구|[관리 안내](docs/BACKUP.md)|

링크는 연구 PC의 로컬 복사본을 기준으로 한다. GitHub에는 선별한 소스·설정·요약만 올린다. 모델, 영상, 원본 데이터, 기존 이력 묶음은 로컬 보관 대상이다. GitHub에서 내려받은 소스만으로 실험 환경 전체를 복원할 수 없다.

## 다음 실험

새 공통 코드는 src/, 설정은 configs/를 쓴다. 이 폴더에서 `python3 tools/new_run.py 이름`으로 새 기록을 만들고 실험한 코드 버전과 환경, 시드, 입력 모델, 평가 기준을 기록한다. 실제 실행 코드가 상대 경로를 사용하는 경우 outputs 아래에 별도 실행 폴더를 두고 실험 기록에서 연결한다. `python3 tools/index.py`로 목록을 갱신한다. 실험을 마치면 변경한 코드와 요약만 검토해 커밋한다.
