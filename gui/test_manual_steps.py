"""GUI integration with no CAN and no camera. Run with the project's Python."""
import sys, socket, time, tempfile, threading
from pathlib import Path
from unittest.mock import patch

def deny(event, args):
    if event == "socket.__new__" and args[1] == socket.AF_CAN:
        raise AssertionError("No CAN in tests")

sys.addaudithook(deny)
sys.argv.append("--test")
from combined import Combined, App, W
from manual_steps import Left, execute_step, HOME, OPEN_MM, FLOW, np
from core import LIMITS, compute

from hardware.feedback import JointBuffer
import struct

class FakeArm(Left):
    def __init__(self):
        self.stop = threading.Event()
        self.limits = LIMITS.copy()
        self.q, self.width = HOME.copy(), OPEN_MM
        self.sent = []
        self.rates = []
        self.joint_buffer = JointBuffer()
        self.fault = False

    def read_joints(self):
        return self.q.copy()

    def stationary(self, *, home_arrival=False):
        return self.q.copy(), self.width

    def read(self, **kw):
        self.gripper_stamp = time.monotonic()
        return self.q, self.width, getattr(self,"effort",-250) if self.width == 25 else 0, 0, self.gripper_stamp

    def execute(self, src, dst, width, pct, action, loaded, *, task_b, repeat_goal=False):
        assert np.array_equal(self.q, src)
        self.last_pct = pct
        self.rates.append(pct)
        assert task_b == (action == "arm")
        assert loaded == (self.width == 25)
        self.last_repeat = repeat_goal
        self.sent.append(action)
        for v in (31, -24):
            self.joint_buffer.append(time.monotonic(), 0x2A6, struct.pack(">ii", v, 0))
        if self.fault:
            return
        self.q = dst.copy()
        if action != "arm":
            self.width = 25 if action == "close" else OPEN_MM

    def halt(self):
        self.stop.set()

app = W.QApplication([])
app.setStyle("Fusion")
app.setStyleSheet(Path("style.qss").read_text())
with patch.object(App, "job", lambda *args: None):
    w = Combined()
w.timer.stop()
w.show()
w.clean()
folder = tempfile.TemporaryDirectory()
w.logdir = Path(folder.name)
arm = w.arm = FakeArm()
w.sharing = False
w.permit = lambda: True
w.snapshot = lambda: ()
w.points = np.array([[.446, -.055, 4.]])
stats = dict(inside=[True], table_ok=True, pending=[], labels=["Red"], votes=[5], bias=None)
w.vision_stats = stats.copy()
poses = compute(w.points[0], w.limits)[0]
w.approved_goals = np.array(list(poses.values()))
w.display_plan(poses)
assert not w.manual.isEnabled()
w.session_readonly = False
assert w.speed.currentData() == 5 and w.work_speed.currentData() == 5 and w.long_speed.currentData() == 10
w.sim_step = 7
w.vision_stats["bias"] = .104
w.sync()
assert not w.manual.isEnabled() and not w.speed.isEnabled()
assert all(word in w.control_hint.text() for word in ("모의 종료", "깊이 보정"))
w.sim_reset.click()
assert w.speed.isEnabled() and not w.manual.isEnabled()
assert "깊이 보정" in w.control_hint.text()
w.vision_stats = stats.copy()
for key, value in (("bias", .1), ("inside", [False]), ("votes", [2]), ("pending", [1])):
    w.vision_stats[key] = value
    w.sync()
    assert not w.manual.isEnabled()
    w.vision_stats = stats.copy()
w.sync()
w.auto_preview.click()
assert w.play_timer.isActive() and not w.manual.isEnabled()
w.auto_preview.click()
assert not w.play_timer.isActive() and w.play_index == 0
w.sim_reset.click()
assert w.play_index is None and w.view.simulation is None
w.auto_preview.click()
for i in range(7):
    assert w.play_index == i and not w.manual.isEnabled()
    w.play_start -= 5
    w.play_frame()
    assert w.step == 0 and not arm.sent
assert not w.play_timer.isActive() and w.sim_step == 7
assert np.allclose(w.view.simulation[0], HOME)
w.sim_reset.click()
assert w.view.preview_cube is None
print("PASS automatic playback, pause, cancel, return, zero hardware calls")
for _ in FLOW:
    w.rehearse.click()
    assert not arm.sent and w.step == 0 and not w.manual.isEnabled()
w.sim_reset.click()
assert w.manual.isEnabled()
with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.No):
    w.manual.click()
assert not arm.sent
arm.stop.set()
w.sync()
assert not w.manual.isEnabled()
arm.stop.clear()
w.sync()
def vision(*args, **kw):
    kw["stats"].update(stats)
    return w.points.copy()
with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.Yes), patch("manual_steps.estimate", vision):
    for i in range(7):
        if i == 2:
            arm.effort = 0
        chosen = [5, 3, 5, 2, 1, 3, 5][i]
        assert w.work_speed.isEnabled() and w.long_speed.isEnabled()
        w.long_speed.setCurrentIndex(w.long_speed.findData(6))
        w.work_speed.setCurrentIndex(w.work_speed.findData(chosen))
        assert w.manual.isEnabled(), w.manual_reason()
        w.manual.click()
        assert not w.manual.isEnabled() and not w.transfer.isEnabled()
        end = time.monotonic()+12
        while w.busy and time.monotonic()<end:
            app.processEvents()
            time.sleep(.01)
        assert arm.last_pct == [6,3,1,2,1,1,6][i]
        if i in (4,5):
            assert np.array_equal(arm.q, w.approved_goals[2])
        assert "초과 1/2개" in w.j3_result.text()
        assert arm.joint_buffer.j3_capture is None
        assert w.step == len(arm.sent) == i+1, w.log.toPlainText()
        if i == 2:
            for effort in (0, -250):
                assert w.recheck.isEnabled() and not w.manual.isEnabled()
                assert "인양 보류" in w.control_hint.text()
                arm.effort = effort
                w.recheck.click()
                while w.busy and time.monotonic()<end:
                    app.processEvents()
                    time.sleep(.01)
                assert len(arm.sent) == 3 and not arm.stop.is_set()
            assert w.manual.isEnabled() and not arm.grip_block
        assert not w.transfer.isEnabled()
assert not w.manual.isEnabled() and arm.sent == ["arm","arm","close","arm","arm","open","arm"]
bad = FakeArm()
try:
    execute_step(bad,w.approved_goals,0,lambda: False)
    raise AssertionError
except RuntimeError:
    assert not bad.sent
bad.q = w.approved_goals[1]
bad.fault = True
try:
    execute_step(bad,w.approved_goals,2,lambda: True)
    raise AssertionError
except RuntimeError:
    assert bad.stop.is_set()
arm.sent.clear()
# Verify the GUI transaction with a synthetic independent reference.
from core import saved
data = saved(1)
def snap(include_pose=False):
    return (data, HOME.copy()) if include_pose else data

def observation(*args, stats, **kw):
    stats.update(inside=[True], table_ok=True, pending=[], labels=["Green"], votes=[5], bias=.104)
    return np.array([[.430, -.073, -16.]])

def click_wait(button):
    assert button.isEnabled(), w.log.toPlainText()
    button.click()
    deadline = time.monotonic()+20
    while w.busy and time.monotonic()<deadline:
        app.processEvents()
        time.sleep(.01)
    assert not w.busy
    app.processEvents()

from core import tcp, CARRY_Z
def fresh(*args, stats, **kw):
    stats.update(inside=[True], table_ok=True, pending=[], labels=["Green"],
                 votes=[5], bias=None, counts=[1]*5)
    return np.array([[.430, -.073, -16.]])

assert "다음 큐브" in w.capture.text()
w.reference_xy.setText("446,-55")
with patch.object(w, "snapshot", return_value=data) as burst, patch("app.estimate", fresh):
    click_wait(w.capture)
    burst.assert_called_once()
    assert w.step == 0 and not arm.sent and not w.reference_xy.text()
    assert w.vision_stats["labels"] == ["Green"] and w.manual.isEnabled(), w.log.toPlainText()
    for key in ("above_pick", "above_bin"):
        assert abs(tcp(w.poses[key])[2] - CARRY_Z) <= 1e-5

from manual_steps import check_scene
from core import yaw_distance
assert yaw_distance(-44,44) == 2
for angle in (-45,-32,32,45):
    assert not check_scene(np.array([[.43,-.073,angle]]), stats)
assert check_scene(np.array([[.43,-.073,46]]), stats)
assert w.long_speed.findData(30) == w.long_speed.findData(50) == -1
assert max(w.work_speed.itemData(i) for i in range(w.work_speed.count())) == 5
w.long_speed.setCurrentIndex(w.long_speed.findData(20))
assert w.long_speed.currentData() == 20 and w.work_speed.currentData() == 5
with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.No) as cancel:
    click_wait(w.cycle_button)
    assert "긴 이동 20%" in cancel.call_args.args[2]
    assert not arm.sent
with patch("manual_steps.estimate", fresh), patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.Yes) as ask:
    click_wait(w.cycle_button)
    ask.assert_called_once()
    assert arm.rates[-7:] == [20,5,1,5,5,1,20]
assert w.step == 7 and not w.cycle_button.isEnabled(), w.log.toPlainText()
assert arm.sent == ["arm","arm","close","arm","arm","open","arm"]
assert np.allclose(arm.q, HOME) and len(arm.sent) == 7
arm.sent.clear()
def empty_scene(*args, stats, **kw):
    stats.update(inside=[], table_ok=True, pending=[], labels=[], votes=[], bias=None, counts=[0]*5)
    return np.empty((0,3))
with patch.object(w, "snapshot", return_value=data), patch("app.estimate", empty_scene):
    click_wait(w.capture)
    assert not w.poses and w.approved_goals is None and not w.manual.isEnabled() and not arm.sent
print("PASS second cycle, shared Z, empty scene invalidates goals")
w.clean()
w.sync()
with patch.object(w, "snapshot", snap), patch("verify_pose.estimate", observation), \
     patch("core.estimate", observation), patch("manual_steps.estimate", observation), \
     patch.object(W.QMessageBox, "information"), patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.Yes):
    for value in ("", "440,-73", "431,-73"):
        w.reference_xy.setText(value)
        click_wait(w.verify)
        assert not arm.sent
        if value != "431,-73":
            assert not w.manual.isEnabled() and w.verified_trial is None
    assert not w.cycle_button.isEnabled()
    assert w.verified_trial and w.manual.isEnabled(), w.log.toPlainText()
    assert w.verified_trial[1]["target_xy_mm"] == [431,-73]
    def moved(*args, **kw):
        return observation(*args, **kw) + [.01,0,0]
    with patch("manual_steps.estimate", moved):
        click_wait(w.manual)
        assert not arm.sent and w.step == 0
        assert w.verified_trial is None and not w.manual.isEnabled()
    click_wait(w.verify)
    assert not w.repeat_goal.isEnabled()
    w.long_speed.setCurrentIndex(w.long_speed.findData(1))
    assert w.repeat_goal.isEnabled() and not w.repeat_goal.isChecked()
    w.repeat_goal.click()
    click_wait(w.manual)
    assert arm.last_repeat and arm.last_pct == 1
    assert w.step == 1 and "복귀" in w.manual.text(), w.log.toPlainText()
    click_wait(w.manual)
    assert not arm.last_repeat and arm.last_pct == 1
    assert w.step == 7 and np.allclose(arm.q, HOME) and arm.sent == ["arm","arm"]
    w.clean()
    assert w.verified_trial is None
print("PASS verified XY, missing/incorrect reference, moved cube, approach, return")

arm.sent.clear()
arm.effort = 0
w.sync()
with patch.object(w, "snapshot", return_value=data), patch("app.estimate", fresh), patch("manual_steps.estimate", fresh), patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.Yes):
    w.photo(preview=True)
    end = time.monotonic()+20
    while w.busy and time.monotonic()<end:
        app.processEvents()
        time.sleep(.01)
    click_wait(w.cycle_button)
    assert arm.sent == ["arm","arm","close"] and w.step == 3 and arm.grip_block
    assert not w.cycle_button.isEnabled()
print("PASS automatic one-cycle confirmation, cancellation, grasp hold and yaw boundary")
w.view.carried = False
w.arm = None
w.close()
print("PASS 7 previews, 7 individual confirmations, cancellation, invalid source, ownership loss, grasp fault")
