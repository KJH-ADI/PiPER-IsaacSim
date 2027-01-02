"""Offline MOVE J comparison. Replays observations, never predicts plant response."""
import csv
import json
import math
import socket
import struct
import sys
from pathlib import Path


def block_can(event, args):
    if event == "socket.__new__" and args[1] == socket.AF_CAN:
        raise PermissionError("Offline replay cannot open CAN")


class Memory:
    class CAN_STATUS:
        SEND_MESSAGE_SUCCESS = object()

    def __init__(self):
        self.frames = []

    def SendCanMessage(self, key, data):
        self.frames.append((key, bytes(data)))
        return self.CAN_STATUS.SEND_MESSAGE_SUCCESS


def replay(rows, target):
    # This process is dedicated to offline SDK use.
    sys.addaudithook(block_can)
    import can
    from piper_sdk import C_PiperInterface_V2

    sdk = C_PiperInterface_V2("offline-movej", False, can_auto_init=False)
    sink = Memory()
    sdk._C_PiperInterface_V2__arm_can = sink
    goal = tuple(round(x * 1000) for x in target)
    expected = [(0x151, bytes([1, 1, 1, 0, 0, 0, 0, 0]))]
    expected += [(0x155+i, struct.pack(">ii", *goal[2*i:2*i+2])) for i in range(3)]
    if len(rows) < 2 or rows[0][-1] != 0:
        raise ValueError("Missing initial stationary sample")
    settled = 0
    start = last = rows[0][0]
    for cycle, row in enumerate(rows[1:], 1):
        stamp, *angles, width, effort, motion = row
        if not all(map(math.isfinite, row)) or not 0 < stamp-last < .05 or motion not in (0, 1):
            raise ValueError("Invalid replay sample")
        last = stamp
        sink.frames.clear()
        sdk.MotionCtrl_2(1, 1, 1, 0)
        sdk.JointCtrl(*goal)
        if sink.frames != expected:
            raise ValueError("SDK frame mismatch")
        # The CSV retained only motion_status. Other status bytes are synthetic.
        packet = bytes([1, 0, 1, 0, int(motion), 0, 0, 0])
        sdk.ParseCANFrame(can.Message(arbitration_id=0x2A1, is_extended_id=False, data=packet))
        status = sdk.GetArmStatus().arm_status
        if status.motion_status != motion:
            raise ValueError("SDK motion status mismatch")
        error = max(abs(a-b) for a, b in zip(angles, target, strict=True))
        settled = settled+1 if status.motion_status == 0 and error <= .2 else 0
        if settled >= 10:
            break
    return dict(elapsed_s=round(last-start, 4), recorded_samples=len(rows),
                single_goal_frames=len(expected), repeated_frames=cycle*len(expected),
                status_reads=cycle, last_motion_status=int(status.motion_status),
                last_max_error_deg=round(error, 3), arrived=settled>=10,
                hardware_transmissions=0)


if __name__ == "__main__":
    logs = Path(__file__).resolve().parent / "logs"
    with (logs / "manual_1798881812394596136_1.csv").open() as f:
        rows = [list(map(float, row)) for row in list(csv.reader(f))[1:]]
    # Freeze the matching incident goal: logs/real.json changes after a new plan.
    target = [-9.68629250874308, 116.55039603652716, -97.28620720898047,
              .00023186308772555684, 68.73483924238982, 7.31344933809139]
    print(json.dumps(replay(rows, target), indent=2))
