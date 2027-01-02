# GUI 검증

[장비 없이 시작하기](../../docs/02_Installation.md) · [합성 RGB-D 실습](../../examples/README.md)

[소스 안내](../src/README.md) · [복원 조건](../RESTORE.md) · [실물 기록](../VALIDATION.md)

아래 명령은 저장소 최상위에서 시작한다. 테스트 스크립트는 이 폴더에 있고, 설정과 화면 파일은 작업 디렉터리인 `gui/src`에서 읽는다.

## 장비 없이 확인하는 항목

외부 모델과 로봇 SDK 없이 통신 점유 판정에 사용하는 예제 입력을 검사한다.

```bash
cd gui/src
PYTHONPATH="$PWD" python3 -B ../tests/test_bus_probe.py
```

## 연구 환경을 복원한 뒤 확인하는 항목

같은 `gui/src`에서 실행한다. 모의 장치로 수동 승인, 자동 한 사이클, 파지 보류와 취소를 확인한다.

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH="$PWD" /opt/isaacsim/current/python.sh -B ../tests/test_manual_steps.py
QT_QPA_PLATFORM=offscreen /opt/isaacsim/current/python.sh -B combined.py --offline --test
```

[접촉 재생](test_grip_contact.py)과 [실측 한계 재생](test_limit_fault.py)은 저장소에 없는 원본 로그가 필요하다. [기존 제어기 비교](test_controller_parity.py)는 저장소 루트의 별도 `PiPER_Controller/` 사본도 사용한다. 시험별 준비물이 다르므로 필요한 파일만 선택해 실행한다.
