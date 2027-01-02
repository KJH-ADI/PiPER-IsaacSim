import sys, socket
from unittest.mock import patch


def no_can(event, args):
    if event == "socket.__new__" and args[1] == socket.AF_CAN:
        raise RuntimeError("Unexpected CAN")


sys.addaudithook(no_can)
from combined import Combined, App, W, HERE, ORDER, C

app = W.QApplication([])
with patch.object(App, "photo", App.clean), patch.object(App, "detect"):
    w = Combined()
w.clean()
w.arm = type("FeedbackOnly", (), {"limits": None})()
w.sync()
assert w.preview_rows is None and not w.ready.isEnabled()
with patch.object(App, "ask_control") as handover:
    w.ask_control()
    handover.assert_not_called()
w.load_preview(HERE / "poses.json")
assert not w.poses and not w.points and len(w.view.routes) == 5
assert not any(
    b.isEnabled()
    for b in (
        w.ready,
        w.arm_only,
        w.jawprep,
        w.query,
        w.off_button,
        w.closejaw,
        w.openjaw,
    )
)
for n, a in enumerate(ORDER, 1):
    w.moves[a].click()
    assert w.order == 0 and w.step == 0 and not w.transfer.isEnabled() and not w.moves[a].isEnabled()
w.exit_b.click()
assert w.preview_rows is None and not w.poses and not w.view.routes
assert not any(b.isEnabled() for b in w.moves)
w.sharing = False
w.session_readonly = False
w.sync()
assert not w.ready.isEnabled()
w.arm.limits = w.limits.copy()
w.sync()
assert w.ready.isEnabled() and w.arm_only.isEnabled()
assert not any(b.isEnabled() for b in w.moves)
w.arm = None
w.close()
print("PASS saved poses, blocked stale handoff, shared-mode blocks, no live goal reuse")
