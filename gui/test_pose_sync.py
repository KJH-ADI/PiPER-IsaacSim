"""Offline regression for the GUI crash after control preparation."""
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import time

sys.argv.append("--test")
from combined import Combined, App, W
from core import np

app = W.QApplication([])
with patch.object(App, "job", lambda *args: None):
    win = Combined()
win.timer.stop()
win.clean()
win.arm = SimpleNamespace(limits=win.limits.copy())
win.points = np.array([[.467, -.1045, -24.]])
win.vision_stats = dict(inside=[True], labels=["Green"], votes=[4], pending=[], bias=.102)
with tempfile.TemporaryDirectory() as folder:
    win.logdir = Path(folder)
    for angle in [-24., 24., -20., 20., 0., -22.]:
        win.points[0, 2] = angle
        win.sync()
        assert win.calc.isEnabled()
        assert not any(b.isEnabled() for b in [*win.moves, win.closejaw, win.openjaw])
    win.calc.click()
    deadline = time.monotonic() + 8
    while win.busy and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert not win.busy and len(win.poses) == 4, win.log.toPlainText()
    assert not any(b.isEnabled() for b in [*win.moves, win.closejaw, win.openjaw])
    print("PASS ready, single cube, yaw boundary, 4 poses, motion disabled")
win.arm = None
win.close()
