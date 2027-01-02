# 07　어디에서 멈췄는지 확인하기

[목차](README.md) · [설치로 돌아가기](02_Installation.md)

| 증상 | 먼저 확인할 것 |
|---|---|
| Windows에서 `py`를 찾지 못함 | `python --version`이 3.12이면 `python -m venv .venv`로 가상환경을 만든다. 이후에는 가상환경의 실행 파일을 직접 쓴다. |
| Ubuntu에서 `ensurepip is not available` | Python 3.12용 `python3.12-venv` 패키지가 설치돼 있는지 확인하고 환경을 다시 만든다. |
| `No module named cv2` 또는 `numpy` | 예제 실행에 쓰는 Python으로 `python -m pip install -r examples/requirements.txt`를 실행한다. Isaac Sim 환경과 섞지 않는다. |
| `examples/demo.py` 또는 샘플을 찾지 못함 | 저장소 전체를 내려받았는지 확인한다. 루트에 `examples/`와 `gui/src/`가 모두 있어야 한다. |
| `BLOCKED_DEPTH` | `--case no-depth`에서 의도한 결과다. 기본 예제에서도 보이면 두 PNG를 원본으로 복원한다. |
| `HOLD_GRIP` | `--case no-grip`에서 의도한 결과다. 세 단계까지만 출력되는지 본다. |
| `Sample mismatch` | 합성 좌표와 저장 자세가 맞지 않는다. [샘플 설정](../examples/sample/scene.json)과 PNG를 같은 버전으로 복원한다. |
| `pxr`, `PyQt5`, `coal` 또는 `workcell.usdc` 오류 | 연구실 GUI를 실행 중인지 확인한다. 공개 실습은 `python examples/demo.py`로 시작한다. |
| HTML이 안 보임 | `--html replay.html`을 붙이고 실행한 폴더의 파일을 최신 브라우저로 연다. 터미널 출력만으로도 테스트할 수 있다. |

문제를 공유할 때는 운영체제, Python 버전, 실행한 명령과 마지막 오류를 적는다. 계정 정보, 토큰, 장비 일련번호, 원본 센서 로그는 제외한다.
