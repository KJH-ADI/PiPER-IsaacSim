# V4.2 | 코드 읽는 순서

[실물 연구 홈](../README.md) · [환경 복원](../RESTORE.md) · [모의 검증](../tests/README.md)

| 순서 | 진입점 | 역할 |
|---|---|---|
| 1. 촬영 | [combined.py](combined.py) · [app.py](app.py) | 화면과 촬영 시점의 관절 상태를 연결한다. |
| 2. 인식 | [piper_a/detect.py](piper_a/detect.py) | 색상과 깊이 영상에서 큐브 중심과 방향을 구한다. |
| 3. 목표 계산 | [piper_a/targets.py](piper_a/targets.py) · [core.py](core.py) | 목표 좌표를 여섯 관절의 각도로 바꾸고 동작 순서를 정한다. |
| 4. 단계 진행 | [manual_steps.py](manual_steps.py) | 수동과 자동이 같은 단계 함수를 사용한다. 구간에 따라 속도를 선택한다. |
| 5. 장치 제어 | [hardware/device.py](hardware/device.py) · [feedback.py](hardware/feedback.py) | 관절 명령을 보내고 도착 여부와 그리퍼 상태를 확인한다. |

## 실행 경로를 구분하는 방법

- [Controller 복사본](controller_copy/shared_ui.py)은 명령을 메모리에 기록해 전달값을 확인한다.
- 실물 이동은 **MOVE J**로 목표 관절각을 보낸다. [예상 경로](scene3d.py)는 화면에서 확인하는 보간 결과이며 손끝의 직선 이동을 보장하지 않는다.
- [원격 화면](web_control.py)은 실험용이다. 피드백 갱신이 중단된 사례는 [검증 기록](../VALIDATION.md)에 남겼다.

기존 실행 진입점은 [gui/combined.sh](../combined.sh)다. 실물 장치에 연결할 수 있으므로 코드 검토에는 [오프라인 테스트](../tests/README.md)를 사용한다.
