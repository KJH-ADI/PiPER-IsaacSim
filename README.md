# PiPER | 손목 카메라로 큐브 옮기기

PiPER 왼팔이 손목 카메라로 큐브를 찾아 집고 상자에 옮기는 과정을 연구한다. 실물에서는 **다음 동작을 시작할 조건**을, Isaac Sim에서는 **놓은 큐브의 안정성**을 확인했다.

| 연구 | 실험 결과 | 자세히 보기 |
|---|---|---|
| [**실물 로봇 · V4.2**](gui/README.md) | 6회 요청 중 2회는 접근 전 차단, 이동한 4회는 모두 복귀 | [개발 과정](gui/docs/README.md) · [실측표](gui/VALIDATION.md) |
| [**Isaac Sim**](docs/ISAAC_SIM.md) | 405개 중 안정적으로 놓인 큐브는 복귀 방식에 따라 389개와 374개 | [단계별 연구](docs/PHASES.md) · [평가표](outputs/Piper108/results.csv) |

## 실물 연구는 어떻게 발전했나

[**V1–V2**](gui/docs/V1-V2.md)에서 카메라 좌표를 관절 명령으로 바꿨다. [**V3**](gui/docs/V3.md)에서는 그리퍼가 물체에 닿아 멈춘 뒤 파지를 따로 확인했다. [**V4**](gui/docs/V4.md)는 이 판단을 자동화해 한 번 승인하면 큐브 하나를 옮기고 돌아온다.

**다음 실험**　[V5에서 색과 크기가 다른 물체를 하나씩 시험할 계획이다.](gui/docs/V5.md)

<details>
<summary>소스 코드와 실험 자료</summary>

- 실물 GUI　[실행 코드](gui/src/README.md) · [테스트](gui/tests/README.md) · [버전별 릴리스](https://github.com/KJH-ADI/PiPER-IsaacSim/releases)
- 시뮬레이션　[연구 계획 PDF](outputs/PiPER_Research_Plan.pdf) · [실험 자료](outputs/) · [분석 도구](tools/)

</details>
