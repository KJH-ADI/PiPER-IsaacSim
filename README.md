# PiPER | 손목 카메라로 큐브 옮기기

PiPER 왼팔이 큐브 하나를 찾아 집고 상자 위에서 놓은 뒤 준비 자세로 돌아온다. **처음이라면 로봇 없이** 아래 예제로 큐브를 인식하고 일곱 단계의 목표 자세를 확인할 수 있다.

[**설치하고 실행하기**](docs/02_Installation.md)　·　[**예제와 예상 출력**](examples/README.md)　·　[**전체 안내서**](docs/README.md)

![손목 카메라에 잡힌 흰 상자 안의 빨간 큐브와 열린 그리퍼](media/first-placement.jpg)

*초기 실물 시험 · 2026년 12월 27일*　왼쪽은 큐브를 놓은 뒤의 손목 영상이다. 오른쪽은 당시 장치 피드백과 이전 접근 기록이다. [V4.2 작동 화면](gui/README.md)과 [1월 2일 실물 검증](gui/VALIDATION.md)은 별도로 볼 수 있다.

## 처음 따라 하기

Python 3.12 가상환경에서 저장소 최상위를 기준으로 실행한다. [Windows와 Linux 설치 과정](docs/02_Installation.md)에는 다운로드부터 환경 구성까지 포함돼 있다.

```bash
python -m pip install -r examples/requirements.txt
python examples/demo.py --html replay.html
```

`replay.html`을 열고 **닫기**와 **인양**을 차례로 펼쳐 본다. 영상의 위치와 방향은 V4 인식기가 계산한다. 관절각은 고정된 예제에 맞춰 저장한 값을 재생한다. 실물 명령은 보내지 않는다.

## 두 가지 연구

| 연구 | 확인한 결과 | 기록 |
|---|---|---|
| [실물 로봇 · V4.2](gui/README.md) | 6회 요청 중 2회는 접근 전 차단, 이동한 4회는 모두 복귀 | [V1–V5 개발 과정](gui/docs/README.md) · [6회 실행 그래프](gui/VALIDATION.md) |
| [Isaac Sim](docs/ISAAC_SIM.md) | 405개 중 안정적으로 놓인 큐브는 복귀 방식에 따라 389개와 374개 | [단계별 연구](docs/PHASES.md) · [배치별 비교](outputs/Piper108/stats.md) |

[실행 코드](gui/src/README.md) · [테스트](gui/tests/README.md) · [릴리스](https://github.com/KJH-ADI/PiPER-IsaacSim/releases) · [V5 연구 계획](gui/docs/V5.md)
