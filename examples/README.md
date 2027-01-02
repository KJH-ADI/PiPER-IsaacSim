# 첫 실습 | 로봇 없이 큐브 하나 옮기기

[프로젝트 홈](../README.md) · [설치 방법](../docs/02_Installation.md) · [문제 해결](../docs/07_Troubleshooting.md)

목표는 **영상에서 계산하는 값**과 **로봇이 다음 단계로 넘어갈 조건**을 직접 확인하는 것이다. 로봇, 카메라, GPU, Isaac Sim이 필요 없다. 모든 명령은 저장소 최상위에서 예제용 Python 환경으로 실행한다.

![합성 영상에서 검출한 초록 큐브를 기준 위치와 비교한 뒤 저장된 목표 자세를 재생하는 과정](../media/vision-pick.svg)

## 1. 정상 장면 확인

```bash
python examples/demo.py --html replay.html
```

브라우저에서 생성된 `replay.html`을 열어 각 단계를 펼친다. 초록 큐브의 흰 윤곽과 여섯 관절의 저장 목표각이 표시된다. 인터넷 연결과 웹 서버가 필요 없다.

```text
Green 5/5 | X=444.52 mm Y=-54.30 mm yaw=4.0 deg
1/7 approach  MOVE J 20% above_pick
2/7 descend   MOVE J 5%  pick
3/7 close     GRIPPER    pick
4/7 lift      MOVE J 5%  above_pick
5/7 carry     MOVE J 5%  above_bin
6/7 open      GRIPPER    above_bin
7/7 home      MOVE J 20% home
REPLAY_COMPLETE
```

접근과 인양에서 같은 자세를 쓴다. 닫기와 열기에서는 팔의 목표각이 바뀌지 않는다. 그 결과 네 자세로 일곱 단계를 표현할 수 있다.

## 2. 같은 장면에서 두 조건 바꿔 보기

| 명령 | 바뀌는 입력 | 마지막 출력 | 진행한 단계 |
|---|---|---|---|
| `python examples/demo.py --case no-depth` | 깊이 영상만 0으로 설정 | `BLOCKED_DEPTH` | 접근 전 차단 |
| `python examples/demo.py --case no-grip` | 닫기 후 파지 미확인을 모의 입력 | `HOLD_GRIP` | 3단계에서 인양 보류 |

각 명령 뒤에 `--html hold.html`처럼 다른 출력 이름을 붙여 두 결과를 비교할 수 있다. 같은 이름을 지정하면 해당 HTML을 덮어쓴다.

## 3. 실제로 실행되는 범위

- **계산**　V4의 [인식기](../gui/src/piper_a/detect.py)가 색상·깊이 영상에서 X, Y, 회전을 추정한다. 기준 위치는 검출 후 대조에만 쓴다.
- **재생**　예제 기준에서 위치 1 mm, 각도 2° 이내일 때 [저장 자세 검사](../gui/src/pose_file.py)를 거쳐 [공개된 관절각](../gui/src/poses.json)을 표시한다. 이 허용치는 합성 샘플의 회귀 테스트용이다.
- **모의 입력**　파지 결과는 예제에서 지정한다. 이 실습은 새 목표의 역기구학, 충돌 검사, 실시간 피드백, 물리적 파지나 안착을 검증하지 않는다. [전체 GUI의 조건](../gui/RESTORE.md)은 별도다.

## 샘플과 테스트

[sample](sample/)에는 실물 센서 원본 대신 합성한 640×480 영상 다섯 쌍을 세로로 이어 저장했다. 색상은 RGB 8비트, 깊이는 16비트 mm다. 배경 깊이는 320 mm이고 큐브 윗면에는 프레임별로 최대 1 mm의 깊이 변화를 넣었다. [장면 설정](sample/scene.json)의 기준 좌표는 저장된 집기 자세의 TCP를 연구실 모델에서 계산한 값에 맞췄다. 카메라 자세는 예제 전용이다.

```bash
python examples/test_demo.py
```

네 가지 검사가 통과하면 마지막에 `OK`가 나온다. 입력을 다시 만들 때만 `python examples/make_sample.py`를 실행한다. 이 명령은 두 PNG를 덮어쓴다.
