"""Passive joint telemetry. Never clamp readings or invoke a motion method."""
import struct
import time
from collections import deque
from pathlib import Path

import numpy as np

JOINT_IDS = (0x2A5, 0x2A6, 0x2A7)


def joint_sample(latest, now):
    """Decode one coherent snapshot in degrees. No control-state dependencies."""
    if any(i not in latest or now-latest[i][0] >= .05 for i in JOINT_IDS):
        raise RuntimeError("CAN 피드백 지연")
    stamps = [latest[i][0] for i in JOINT_IDS]
    if max(stamps)-min(stamps) >= .01:
        raise RuntimeError("관절 시각 불일치")
    words = struct.unpack(">6i", b"".join(latest[i][1] for i in JOINT_IDS))
    return np.array(words) / 1000, stamps


class JointBuffer:
    """Single receiver, single GUI consumer. No filesystem I/O in CAN listener."""
    def __init__(self):
        self.frames = deque(maxlen=32768)
        self.j3_capture = None
        self.sequence = 0
        self.consumed = 0

    def append(self, stamp, key, payload):
        capture = self.j3_capture
        if key == 0x2A6 and capture is not None:
            capture.append((stamp, payload))
        self.sequence += 1
        self.frames.append((self.sequence, stamp, key, payload))

    def drain(self):
        n = len(self.frames)
        if not n:
            return "", 0
        frames = [self.frames.popleft() for _ in range(n)]
        lost = frames[0][0]-self.consumed-1
        self.consumed = frames[-1][0]
        rows = []
        for seq, stamp, key, payload in frames:
            first = 1+2*(key-JOINT_IDS[0])
            a,b = struct.unpack(">ii", payload)
            rows.append(f"{seq},{stamp:.9f},0x{key:X},J{first},{a},J{first+1},{b},{payload.hex()}\n")
        return "".join(rows), lost


class JointLog:
    """Rotating raw CSV, 4 files per GUI session, approximately 8 MiB each."""
    def __init__(self):
        self.session = time.time_ns()
        self.index = 0
        self.size = 0
        self.error = None

    def flush(self, folder, buffer):
        if buffer is None:
            return
        text, lost = buffer.drain()
        if not text or self.error:
            return
        if self.size >= 8*1024*1024:
            self.index = (self.index+1)%4
            self.size = 0
        path = Path(folder)/f"feedback_{self.session}_{self.index}.csv"
        try:
            with path.open("a" if self.size else "w",encoding="ascii") as f:
                if not self.size:
                    f.write("seq,monotonic_s,can_id,axis_a,mdeg_a,axis_b,mdeg_b,raw_hex\n")
                f.write(text)
                self.size = f.tell()
        except OSError as exc:
            self.error = str(exc)
            return "원본 관절 기록 중단 · "+self.error
        if lost:
            return f"원본 관절 버퍼 초과 · {lost}개 프레임 누락"
