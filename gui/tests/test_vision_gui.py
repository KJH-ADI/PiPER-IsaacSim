"""Offline GUI replay. Pass a partial and a complete RGB-D burst in that order."""
import sys
from unittest.mock import patch
from pathlib import Path
import tempfile
import time
sys.argv.append("--test")
from combined import Combined, App, W
from core import HOME, OPEN_MM, np

app = W.QApplication([])
with patch.object(App, "job", lambda *args: None):
    win = Combined()
win.timer.stop()
win.clean()
folder = tempfile.TemporaryDirectory()
win.logdir = Path(folder.name)

class Feedback:
    limits = None
    def read(self, ready):
        return HOME.copy(), OPEN_MM, 0, 0, 0

class Camera:
    calls = 0
    def burst(self):
        self.calls += 1
        with np.load(sys.argv[min(self.calls, 2)]) as a:
            return a["rgb"], a["depth"], a["k"]

def click(btn):
    assert btn.isEnabled(), (btn.text(), win.log.toPlainText())
    btn.click()
    until = time.monotonic() + 6
    while win.busy and time.monotonic() < until:
        app.processEvents()
        time.sleep(.01)
    assert not win.busy, win.status.text()

win.arm, win.cam = Feedback(), Camera()
win.sync()
win.show()
click(win.capture)
click(win.find)
assert win.cam.calls == 2, win.log.toPlainText()
assert set(win.view.cube_labels) == {"Blue", "Red", "Green", "Yellow"}
assert len(win.points) == len(win.video.pix) == 4
for i, inside in enumerate(win.vision_stats["inside"]):
    win.video.picked.emit(i)
    assert win.calc.isEnabled() == inside
click(win.find)
assert win.cam.calls == 3 and len(win.points) == 4
assert not win.transfer.isEnabled()
app.processEvents()
if "--save" in sys.argv:
    win.grab().save("/tmp/v3fix/gui.png")
print("PASS", win.view.cube_labels, win.coords.text())
win.arm = win.cam = None
win.close()
