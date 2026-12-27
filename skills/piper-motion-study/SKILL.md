---
name: piper-motion-study
description: Reproduce and audit the ADI PiPER left-arm Isaac Sim motion study, compare SAC trajectories, camera delay and timing, and preserve simulation versus physical results. Use for this lab's simulation and read-only log review. Does not control physical devices.
---

# PiPER 동작 비교

작업 폴더에서 outputs/PiperMotionStudy/plan.md 와 README.md, schedule.json을 먼저 읽고 이번 요청과 맞는 범위를 정한다. 이 프로젝트의 기존 실험은 ~/projects/PiPER-IsaacSim/outputs 에 있다. 폴더를 옮겼다면 현재 작업공간 경로를 우선한다.

- League/SAC.pt 원본과 사용 중인 정책의 바이트를 대조한다. 같은 표식, 시드, 물성, 보정 횟수, 파지 검사, 정착 기준을 사용해야 한 묶음이다. BaseRepeat는 반복성 검사다. 중단된 시도나 대조군을 추가 독립 표본으로 세지 않는다.
- 기존 실행 폴더의 결과와 코드, 다른 사용자의 프로세스를 보존한다. 새 실행은 같은 부모 아래 별도 폴더로 복제해 README의 실행 절차를 사용한다. GPU 여유, job.lock과 저장공간을 먼저 확인한다. Ruckig은 로컬 구간 생성만 사용한다.
- 실물 기록 조회에는 저장된 JSON, CSV만 읽는다. StaticCal의 실행 파일은 장치를 열 수 있다. 이 스킬로 실물 제어나 자동 배포를 하지 않는다.
- 동작 시간은 물리 틱 수를 120으로 나눠 계산한다. 렌더링 포함 경과 시간, 실물 기록의 명령 간격, 가정한 지연을 구분한다. 손목 영상은 촬영 시각 관절각과 짝지어 월드 좌표로 변환한다. 비동기 지연은 frame과 applied 차이로 확인하고 ready가 거짓인 건수도 보고한다.
- 경유점 끊김은 동일 시간 창의 실제 관절 속도와 저크로 비교한다. 종료 시 좌표만으로 성공을 판정하지 않는다. 70mm 인양, 마지막 120틱과 종료 시점의 안정 여부, 그리퍼 이상, 추종 오차, 접촉 검증 범위를 확인한다.
- 1개와 4개 결과, 기존 대비 이득과 비용, 미검증 항목을 짧게 보고한다. 시뮬레이션 순위로 실물 후보를 삭제하지 않는다. 새 시드 반복과 실물 지연 측정 전에는 속도 설정을 확정하지 않는다.
