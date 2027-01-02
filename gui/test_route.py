import sys, socket


def deny(event, args):
    if event == "socket.__new__" and args[1] == socket.AF_CAN:
        raise AssertionError("CAN disabled")


sys.addaudithook(deny)
from unittest.mock import patch
from test_single_goal import Replay, poses, HOME, OPEN_MM, np
from scripts.joint_control_window import JointControlWindow
from hardware.device import Encoder
from pathlib import Path
import json

p = {k: np.array(v) for k, v in json.loads(Path("poses.json").read_text()).items()}
enc = Encoder()
for q in p.values():
    assert enc.controller_b_goal(q, 5) == enc.goal(q, 5)
print("PASS 5/5 targets match V1 at 5%")
with (
    patch("hardware.device.time.sleep", lambda _: None),
    patch.object(
        JointControlWindow, "command_one", wraps=JointControlWindow.command_one
    ) as spy,
):
    arm = Replay([(HOME, 0)] * 10)
    arm.src=HOME*0
    arm.execute(HOME * 0, HOME, OPEN_MM, 5, "arm", False, ready_only=True)
    assert not spy.called
    src = HOME
    for i, name in enumerate(
        [
            "above_pick",
            "pick",
            "above_pick",
            "above_bin",
            "home",
        ]
    ):
        dst = p[name]
        arm = Replay([(q, 1) for q in np.linspace(src, dst, 101)] + [(dst, 0)] * 10)
        arm.src=src
        from manual_steps import move_speed
        step = (0,1,3,4,6)[i]
        pct = move_speed(step, 5, 10)
        arm.execute(src, dst, OPEN_MM, pct, "arm", False, task_b=True)
        assert arm.calls[0][0][1][2] == [10,5,5,5,10][i]
        assert not arm.stopped and len(arm.calls) == 1 and spy.call_count == i + 1
        src = dst
    print("PASS V1 preparation, 5 B transfers, one set each")

from core import FLOW
from manual_steps import WORK_SPEEDS, LONG_SPEEDS, endpoints
from pose_file import KEYS
goals = [p[k] for k in KEYS]
assert tuple(KEYS) == ("above_pick","pick","above_bin","home")
assert len(FLOW) == 7
src, dst, action = endpoints(goals,5)
assert action == "open" and np.array_equal(src,dst) and np.array_equal(src,p["above_bin"])
for long_pct in LONG_SPEEDS:
    for base in WORK_SPEEDS:
        rates = []
        for i in (0,1,3,4,6):
            src,dst,kind = endpoints(goals,i)
            mode,_ = enc.controller_b_goal(dst,move_speed(i,base,long_pct))
            rates.append(mode[0][1][2])
        assert rates == [long_pct,base,base,base,long_pct]
        print("PASS MOVE J", base, rates)

assert max(LONG_SPEEDS) == 20 and max(WORK_SPEEDS) == 5
for step, pct in [(0,30),(6,50),(1,6),(3,10),(4,20)]:
    src,dst,_ = endpoints(goals,step)
    arm = Replay([])
    try:
        arm.execute(src,dst,OPEN_MM,pct,'arm',step in (3,4),task_b=True)
    except RuntimeError as exc:
        assert '속도 제한' in str(exc) and not arm.calls
    else:
        raise AssertionError((step,pct))
print("PASS 20/5 caps before transmission")
