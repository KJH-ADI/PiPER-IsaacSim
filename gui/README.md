# PiPER Vision Pick | 실물 GUI 소스 안내

[**처음 읽는 분을 위한 연구 흐름**](docs/README.md) · [실물 실험 결과](VALIDATION.md) · [기능 변경 이력](CHANGELOG.md) · [복원 조건](RESTORE.md)

손목 카메라로 큐브 한 개를 인식하고, 선택한 물체를 상자 위로 옮긴 뒤 준비 자세로 돌아오는 과정을 다룬다. 아래 파일은 V4.2 기준이다.

| 개발 단계 | 설명 | 구현 또는 기록 |
|---|---|---|
| 인식과 목표 전달 | [V1–V2](docs/V1-V2.md) | [초기 소스](evidence/v1/README.md) · [전달 시험](evidence/v2/README.md) |
| 실물에서 검증 조건 개선 | [V3](docs/V3.md) | [V3.14 요약](docs/releases/V3.md) |
| 한 번 승인하고 복귀까지 진행 | [V4](docs/V4.md) | [V4.2 요약](docs/releases/V4.md) |
| 크기와 색이 다른 물체 | [V5 계획](docs/V5.md) | 미구현 |

## 제어기와 연결되는 지점

영상에서 계산한 자세는 모의 검증과 실물 동작에 각각 쓰인다. [Controller 복사본](controller_copy/shared_ui.py)은 명령을 메모리에 기록해 전달값을 확인한다. 실물 명령은 [단계 실행 코드](manual_steps.py)에서 [장치 제어 코드](hardware/device.py)로 전달한다.

## 어디부터 읽을까?

| 궁금한 점 | 코드 |
|---|---|
| 버튼이 언제 켜지는가 | [combined.py](combined.py) · [app.py](app.py) |
| 카메라 좌표를 어떻게 관절 목표로 바꾸는가 | [검출](piper_a/detect.py) · [목표 계산](piper_a/targets.py) · [공통 좌표와 순서](core.py) |
| 다음 동작을 허용하는 조건은 무엇인가 | [단계 실행과 승인](manual_steps.py) · [장치 상태와 파지](hardware/device.py) · [CAN 피드백](hardware/feedback.py) |
| 로봇 없이 어떻게 검증했는가 | [모의 장치 테스트](test_manual_steps.py) · [복원에 필요한 자료](RESTORE.md) |
| SSH 화면은 어떤 상태인가 | [실험용 연결 코드](web_control.py) · [피드백 이상 기록](VALIDATION.md) |

## 이력과 복원

[GUI V1](evidence/v1/README.md)은 일부 소스, [GUI V2](evidence/v2/README.md)는 전달 시험과 비교 자료만 남아 있다. 실행 가능한 중간 버전을 임의로 구성하지 않았다. V3.14와 V4.2 태그에는 장치 식별자를 제거한 소스가 담겨 있다. 상세 비교 문서는 두 태그 뒤에 추가했다.

저장소 루트에서 아래 명령으로 코드를 비교한다.

```sh
git diff --stat gui-v3.14 gui-v4.2 -- gui
git diff gui-v3.14 gui-v4.2 -- gui/manual_steps.py gui/hardware/device.py
```

원본 영상·관절 로그·작업대 모델·SDK 바이너리는 별도 보관한다. 먼저 [복원 조건](RESTORE.md)을 확인한다. 원격 제어의 피드백 지연과 미지 물체 파지는 미해결 과제다.
