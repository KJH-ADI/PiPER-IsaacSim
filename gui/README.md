# PiPER Vision Pick

[장비 없이 시작하기](../docs/02_Installation.md) · [합성 RGB-D 실습](../examples/README.md)

**V4.2 · 한 번 승인하면 큐브 한 개를 옮기고 다음 촬영을 기다린다.**

[버전별 개발 과정](docs/README.md)　·　[실물 실험 결과](VALIDATION.md)　·　[소스 코드](src/README.md)　·　[복원 방법](RESTORE.md)

## 한 사이클의 세 가지 판단

| 시점 | 로봇이 하는 일 | 다음 단계로 넘어가는 조건 |
|---|---|---|
| 접근 전 | 선택한 큐브를 다시 촬영 | 작업 영역에 같은 큐브 하나가 확인됨 |
| 파지 후 | 닫기를 멈추고 폭과 저항을 다시 확인 | 파지가 유지됨 |
| 운반 후 | 상자 위에서 놓고 준비 자세로 복귀 | 그리퍼 열림과 복귀가 확인됨 |

25 mm 큐브 네 색을 하나씩 시험했다. 파랑은 두 차례 접근 전에 멈췄고, 다시 촬영한 뒤 복귀까지 마쳤다. 실제로 움직인 네 번의 평균은 **21.5초**였다. 복귀 기록만으로 상자 안착 여부까지 판단할 수는 없다.

## 폴더 안내

| 폴더 | 내용 |
|---|---|
| [docs](docs/README.md) | V1부터 V4까지 바꾼 이유와 V5 계획 |
| [src](src/README.md) | 카메라 인식, 관절 목표 계산, 실물 제어 |
| [tests](tests/README.md) | 모의 장치 시험과 과거 기록을 재생하는 검사 |
| [evidence](evidence/) | V1 초기 소스와 V2 전달 시험 자료 |

[프로젝트 홈](../README.md) · [변경 이력](CHANGELOG.md) · [V3.14 릴리스](https://github.com/KJH-ADI/PiPER-IsaacSim/releases/tag/gui-v3.14) · [V4.2 릴리스](https://github.com/KJH-ADI/PiPER-IsaacSim/releases/tag/gui-v4.2)
