# 03　시스템 구성

[목차](README.md) · [다음 — 물체 인식](04_Vision.md)

```mermaid
flowchart TD
  A["공개 예제 · 합성 RGB-D"] --> C["공통 인식기 · X, Y, 회전"]
  B["연구실 · 손목 영상과 관절각"] --> C
  C --> D["예제 · 기준 위치와 일치하는지 대조"]
  D --> E["저장 자세 검증과 7단계 재생"]
  C --> F["연구실 · 작업대 모델과 역기구학"]
  F --> G["관절 한계와 충돌 검사"]
  G --> H["승인 후 MOVE J 및 그리퍼 제어"]
  H --> I["도착과 파지 상태 확인"]
```

**같은 인식기를 쓰고, 좌표를 얻은 뒤 갈라진다.** 공개 예제는 고정된 샘플과 저장 자세의 일치 여부를 검사한다. 실물 GUI는 새 목표각을 계산하고 센서 응답을 다시 읽는다.

| 찾아볼 위치 | 읽을 부분 |
|---|---|
| [demo.py](../examples/demo.py) | `detect`가 영상을 읽고 `simulate`가 모의 결과를 만든다. |
| [detect.py](../gui/src/piper_a/detect.py) | `estimate`가 영상 다섯 장을 종합한다. |
| [core.py](../gui/src/core.py) | `compute`가 자세 계산을 요청하고 `FLOW`가 작업 순서를 정의한다. |
| [manual_steps.py](../gui/src/manual_steps.py) | `check_scene`과 `execute_step`이 다음 단계를 진행할지 결정한다. |
| [device.py](../gui/src/hardware/device.py) | 실물 통신과 파지 신호 처리를 담당한다. 공개 예제에서는 불러오지 않는다. |

[Isaac Sim의 다중 큐브 연구](ISAAC_SIM.md)는 별도 실험이다. 이 페이지의 모의 재생으로 물리 시뮬레이션이나 상자 안착을 재현하지는 않는다.
