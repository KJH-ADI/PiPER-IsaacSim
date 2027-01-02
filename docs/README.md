# PiPER 실습 안내서

[프로젝트 홈](../README.md) · [예제](../examples/README.md) · [버전별 개발 기록](../gui/docs/README.md)

**첫 실행은 02부터 시작한다.** 프로그램에서 무엇을 계산했는지 궁금하면 03~06을 순서대로 읽는다.

| 순서 | 먼저 답할 질문 |
|---|---|
| [01　장비와 작업 환경](01_Hardware.md) | 실물에는 무엇이 필요하고 예제에서 무엇을 대신했나? |
| [02　설치와 첫 실행](02_Installation.md) | 개인 PC에서 초록 큐브의 좌표를 어떻게 확인하나? |
| [03　시스템 구성](03_Architecture.md) | 공개 예제, 실물 GUI, Isaac Sim은 어디에서 갈라지나? |
| [04　물체 인식](04_Vision.md) | 초록색이 보이는데도 깊이가 없으면 왜 멈추나? |
| [05　좌표 변환과 역기구학](05_Kinematics.md) | 영상의 한 점이 팔의 관절각이 되기까지 어떤 정보가 필요한가? |
| [06　동작과 제어](06_Control.md) | 네 자세로 일곱 단계를 어떻게 수행하나? |
| [07　문제 해결](07_Troubleshooting.md) | 설치 오류와 의도한 중단을 어떻게 구분하나? |

실물 결과는 [V4.2 검증 기록](../gui/VALIDATION.md), 시뮬레이션 결과는 [Isaac Sim 실험](ISAAC_SIM.md)에서 확인한다. 저장소 최상위에서 아래 명령을 실행하면 [평가표를 재집계](../tools/check_results.py)하고 [두 그래프](../tools/render_results.py)가 공개된 CSV와 일치하는지 확인할 수 있다. Python 표준 라이브러리만 사용한다.

```bash
python tools/check_results.py
python tools/render_results.py --check
```
