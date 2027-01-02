"""Passive can0 diagnostics. Absence of traffic does not prove exclusive access."""
from pathlib import Path
import fcntl, os, time

def listeners(root):
    count = 0
    for name in ('all','eff','err','fil','inv','sff'):
        lines = (root / ('rcvlist_'+name)).read_text().splitlines()
        for dev in ('any','can0'):
            rows = [s.split() for s in lines if s.split() and s.split()[0] == dev]
            if not rows and f'({dev}: no entry)' not in (s.strip() for s in lines):
                raise ValueError('unknown filter list')
            if any(len(row)<6 for row in rows):
                raise ValueError('unknown CAN subscriber')
            count += len(rows)
    return count

def lock_busy():
    path = Path(f'/run/user/{os.getuid()}/piper-left-v1.lock')
    with path.open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False

class Probe:
    def __init__(self):
        self.since = None
        self.last = None

    def assess(self, now, sent, slots, locked, expected, command, valid):
        reason = ''
        if not valid:
            reason = '어댑터 또는 피드백 확인 필요'
        elif locked:
            reason = '왼팔 제어 잠금 사용 중'
        elif slots != 1:
            reason = '추가 CAN 연결 확인 필요' if slots else '수신 연결 확인 필요'
        elif expected is not None and expected != sent:
            reason = '외부 송신 감지 · 연결 재확인'
        elif now-command < 3 or (expected is None and self.last is not None and sent != self.last):
            reason = 'CAN 명령 또는 송신 변화 감지'
        self.last = sent
        if reason:
            self.since = None
            return reason
        if self.since is None:
            self.since = now
        return 'can0 사용 여부 확인 중' if now-self.since < 3 else ''

    def check(self, arm):
        from hardware.device import CAN, SERIAL, tx
        try:
            now = time.monotonic()
            valid = (arm is not None and arm.sock.getsockname()[0]=='can0'
                     and (CAN/'device/../serial').read_text().strip()==SERIAL
                     and (CAN/'operstate').read_text().strip()=='up'
                     and not arm.error and arm.thread.is_alive())
            if valid:
                arm.read(False)
            expected = getattr(arm,'expected',None)
            return self.assess(now, tx(), listeners(Path('/proc/net/can')),
                               lock_busy() if expected is None else arm.lockfile.closed,
                               expected, getattr(arm,'external_at',float('-inf')),valid)
        except Exception:
            self.since = None
            return 'CAN 점유 확인 불가'
