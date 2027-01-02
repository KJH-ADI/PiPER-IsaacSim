# 실행 환경과 보존 범위

[장비 없이 시작하기](../docs/02_Installation.md) · [합성 RGB-D 실습](../examples/README.md)

[실물 연구 홈](README.md) · [모의 검증](tests/README.md)

현재 main 브랜치는 실행 파일과 데이터를 `gui/src/`에, 테스트를 `gui/tests/`에 둔다. 기존 V3.14·V4.2 태그에서는 두 종류의 파일이 모두 `gui/`에 있다. **실물 실행 진입점은 두 구조 모두 `gui/combined.sh`다.**

아래 경로는 main의 `gui/src/` 기준이다. 원본 연구실 디렉터리를 덮어쓰지 말고 별도 경로에서 복원한다. 아래 파일은 Git에 없다. 원본과 같은 버전의 로컬 자료에서 복원한다.

| 경로 | 용도 |
|---|---|
| assets/workcell.usdc | Isaac Sim 작업대, 손목 카메라, 기구학 |
| lib/piper_sdk, lib/pyrealsense2 | 로봇 SDK와 카메라 라이브러리 |
| samples/01.npz 등 | 저장 영상 기반 오프라인 실행 |
| history/, logs/, samples/incident_125111/ | 당시 기록을 사용하는 일부 회귀 테스트와 경로 비교 |

같은 리눅스 환경에서 /opt/isaacsim/current/python.sh와 /opt/piper/venv의 Python 3.12, PyQt5를 사용한다. VS Code에서는 gui/를 열고, Python의 작업 디렉터리는 gui/src/로 설정한다. Windows에는 코드와 이력만 보관한다. VS Code 원격 모드는 리눅스에 Xvfb와 Node가 필요하다.

환경을 복원한 뒤 [오프라인 검증 순서](tests/README.md)를 따른다.

보존본에서만 카메라와 CAN 일련번호를 제거했다. 실물 실행에는 해당 장비에서 확인한 PIPER_WRIST_SERIAL과 PIPER_CAN_SERIAL을 각각 로컬 환경 변수로 공급해야 한다. 저장소, 공유 셸 초기화 파일, 문서에 실제 값을 기록하지 않는다. 원래의 기기 일치 검사를 유지한다.

SDK 라이선스 사본은 [gui/notices](notices/LICENSE-PiPER)에 있다. src/scripts/와 src/controller_copy/는 기존 PiPER Controller에서 온 코드와 수정본을 포함한다. 외부 재배포 권한은 별도 확인이 필요하다. 개인 비공개 보관 용도로만 사용한다.
