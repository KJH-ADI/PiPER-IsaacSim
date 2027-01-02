"""Replay the recorded closing stroke; the response to a new hold target is synthetic."""
import socket
import struct
import sys
from unittest.mock import patch

def block_can(event, args):
    if event == "socket.__new__" and args[1] == socket.AF_CAN:
        raise AssertionError("offline only")

sys.addaudithook(block_can)
from core import LIMITS, ROOT, np
from hardware.device import Left, Encoder, GripUnconfirmed, cube_grip

rows = np.loadtxt(ROOT / 'logs/manual_1798888122832395368_3.csv', delimiter=',')
src = rows[0,1:7]

class Replay(Left):
    def __init__(self, after, prefix=rows):
        self.encoder = Encoder()
        self.limits = LIMITS
        self.commands = []
        self.stopped = False
        self.after = after
        self.prefix = iter(prefix)

    def stationary(self):
        return src, rows[0,7]

    def read(self):
        if self.commands and self.commands[-1] == 22.89:
            return src, *self.after, 0, 0
        row = next(self.prefix)
        return row[1:7], row[7], row[8], row[9], row[0]

    def send(self, frames):
        [(key, data)] = frames
        assert key == 0x159
        raw, effort, code, zero = struct.unpack(">iHBB", data)
        assert (effort, code, zero) == (300, 1, 0)
        self.commands.append(raw/1000)

    def halt(self):
        self.stopped = True

    def close_cube(self):
        return self.execute(src, src, rows[0,7], 1, 'close', False)

with patch('hardware.device.time.sleep', lambda _:None):
    arm = Replay((22.89,-310))
    assert arm.close_cube()[1] == 22.89
    assert min(arm.commands)>=22.8 and arm.commands[-1]==22.89 and not arm.stopped
    assert cube_grip(22.89,-310) and not cube_grip(22.7,-310)
    arm = Replay((22.89,-25))
    arm.close_cube()
    assert "인양 보류" in arm.grip_block and not arm.stopped
    for state in ((22.3,-300),):
        arm = Replay(state)
        try:
            arm.close_cube()
        except GripUnconfirmed:
            assert arm.grip_block and not arm.stopped and min(arm.commands)>=22.8
        else:
            raise AssertionError(state)
    for width, effort in [(36.68,-100),(36.68,-500)]:
        blocked = rows.copy()
        blocked[:,7:9] = (width,effort)
        arm = Replay(None,blocked)
        try:
            arm.close_cube()
        except RuntimeError as exc:
            assert arm.stopped and not isinstance(exc, GripUnconfirmed)
        else:
            raise AssertionError("obstruction or overload missed")
print("PASS contact hold, simulated grip, slip, weak force, obstruction and overload")

# Recorded prefix ends 16 readings after contact. Extend only the missing tail.
late = np.loadtxt(ROOT/'logs/manual_1798888602333132739_3.csv', delimiter=',')
src = late[0,1:7]
with patch('hardware.device.time.sleep', lambda _:None):
    arm = Replay(None, np.vstack([late, np.tile(late[-1], (14,1))]))
    arm.close_cube()
    assert arm.commands[-1] == 24.57 and len(arm.commands) == 47
    assert not arm.stopped and "인양 보류" in arm.grip_block
    print("PASS 24.57 contact, 24.64 mm stationary, -75 effort, lift blocked")

from hardware.device import hold_result
def held(*changes):
    observations = [(24.64, -175)] * 15
    for i, value in changes:
        observations[i] = (24.64, value)
    return hold_result(observations)

assert not held((9, -110))
assert held((10, -110))
assert held((1, -110), (7, -110))
assert held((2, -440)) and held((2, 0))
actual = np.loadtxt(ROOT/'logs/manual_1798889071040414725_3.csv', delimiter=',')
assert "0/15" in hold_result(actual[-15:,7:9])
assert "0/15" in hold_result([(24.64,-99)]*15)
print("PASS isolated dip, last five, overload, recorded 20:24 hold and synthetic -99")
