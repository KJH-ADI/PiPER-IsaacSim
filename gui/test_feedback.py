"""Replay stored joint readings without opening CAN or a camera."""
import sys, socket, struct, threading, tempfile, csv
from pathlib import Path
from unittest.mock import patch, Mock

def deny(event, args):
    if event == "socket.__new__" and args[1] == socket.AF_CAN:
        raise AssertionError("offline replay")
sys.addaudithook(deny)
sys.argv.append('--test')
from combined import Combined, App, W
from hardware import device as hw
from hardware.feedback import JointBuffer, JOINT_IDS
from core import LIMITS

app=W.QApplication([])
with patch.object(App, "job", lambda *a:None):
    win=Combined()
win.timer.stop()
win.clean()
arm=object.__new__(hw.Left)
arm.error=""
arm.latest={}
arm.stop=threading.Event()
arm.cam=Mock(error="",buf=[])
arm.expected=0
arm.limits=LIMITS
arm.joint_buffer=JointBuffer()
arm.shutdown=threading.Event()
arm.sock=Mock()
win.cam=arm.cam
win.arm=arm
win.live=False

def replay(j3):
    packets=iter([(0x2a5,struct.pack(">ii",-3959,1145)),
                  (0x2a6,struct.pack(">ii",j3,0)),
                  (0x2a7,struct.pack(">ii",19021,0))])
    def recv(n):
        k,raw=next(packets)
        if k==0x2a7:
            arm.shutdown.set()
        return struct.pack("=IB3x8s",k,8,raw)
    arm.shutdown.clear()
    arm.sock.recv.side_effect=recv
    arm.listen()
    assert not arm.error

with tempfile.TemporaryDirectory() as folder, patch.object(hw,'tx',return_value=0), patch.object(hw,'clock',return_value=10):
    win.logdir=Path(folder)
    replay(31)
    assert arm.read_joints()[2]==.031
    App.tick(win)
    assert "+0.031" in win.current.text()
    arm.latest.update({0x2a1:(10,bytes.fromhex("0100010001000000")),
                       0x2a8:(10,struct.pack(">ihBB",37030,-4,64,0))})
    arm.latest.update({i:(10,bytes(5)+b'@'+bytes(2)) for i in range(0x261,0x267)})
    App.tick(win)
    assert "+0.031" in win.current.text() and not win.alert.isHidden()
    try:
        arm.read(True)
        raise AssertionError("limit must be enforced")
    except hw.JointLimitFault as exc:
        assert exc.row[3]==.031
    replay(43)
    replay(-32)
    assert arm.read(True)[0][2]==-.032
    win.cam.fresh.side_effect=RuntimeError("camera unavailable")
    App.tick(win)
    assert "-0.032" in win.current.text()
    win.flush_joints(final=True)
    win.joint_write.result()
    with next(Path(folder).glob('feedback_*.csv')).open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==9
    assert [int(r["mdeg_a"]) for r in rows if r["axis_a"]=="J3"]==[31,43,-32]
    assert rows[1]["raw_hex"]=="0000001f00000000"
    arm.latest[0x2a6]=(9,arm.latest[0x2a6][1])
    try:
        arm.read_joints()
        raise AssertionError("stale")
    except RuntimeError:
        pass
    win.arm=win.cam=None
    win.close()
print("PASS GUI, raw bytes, intermediate frames, stale data rejection, independent control guard")
