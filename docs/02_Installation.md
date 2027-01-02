# 02　설치와 첫 실행

[목차](README.md) · [예상 출력](../examples/README.md) · [문제 해결](07_Troubleshooting.md)

**준비물**　64비트 Python 3.12와 Git. 그래픽 카드, 로봇, 카메라, GitHub 로그인은 필요 없다. 처음 다운로드하고 패키지를 설치할 때 인터넷을 사용한다. Ubuntu에서 검증했고 Windows 명령은 별도로 제공한다.

## 1. 공개 저장소 받기

```bash
git clone --depth 1 https://github.com/KJH-ADI/PiPER-IsaacSim.git
cd PiPER-IsaacSim
```

Git이 없다면 [ZIP 다운로드](https://github.com/KJH-ADI/PiPER-IsaacSim/archive/refs/heads/main.zip) 후 압축을 풀고 `README.md`, `gui`, `examples`가 보이는 폴더에서 터미널을 연다.

## 2. 운영체제에 맞는 명령 한 묶음 실행

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r examples\requirements.txt
.\.venv\Scripts\python.exe examples\demo.py --html replay.html
Start-Process .\replay.html
```

PowerShell 실행 정책을 바꾸거나 가상환경을 활성화할 필요가 없다. 이후 예시의 `python`은 `.\.venv\Scripts\python.exe`로 대체한다.

### Ubuntu 24.04

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/requirements.txt
python examples/demo.py --html replay.html
```

같은 폴더에 생긴 `replay.html`을 브라우저로 연다. 터미널만 있다면 마지막 줄의 `REPLAY_COMPLETE`와 그 앞의 일곱 단계를 확인한다. HTML을 요청했을 때는 마지막에 파일 이름이 한 줄 더 표시된다.

## 3. 정상 동작과 중단 대조

```bash
python examples/demo.py --case no-depth
python examples/demo.py --case no-grip
python examples/test_demo.py
```

각각 `BLOCKED_DEPTH`, `HOLD_GRIP`, 테스트 결과 `OK`가 나오면 실습을 마쳤다. [시스템 구성](03_Architecture.md)에서 실제 제어와의 차이를 살펴본다.

## 4. 선택 사항 · 저장된 평가표 확인

```bash
python tools/check_results.py
python tools/render_results.py --check
```

첫 명령은 공개한 CSV를 다시 집계한다. `07 paired seconds (61, 85.54, 83.89)`의 세 숫자는 두 방식 모두 완주한 배치 쌍 수와 각 방식의 평균 작업 시간(초)이다.

두 번째 명령은 공개한 그래프와 CSV에서 다시 그린 결과를 비교한다. 두 파일에 모두 `OK`가 나오면 일치한다. 새 시뮬레이션이나 실물 장치 연결은 필요 없다.
