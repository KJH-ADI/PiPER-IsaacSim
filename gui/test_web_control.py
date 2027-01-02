"""Serve the real Qt confirmation flow against a fake receiver. No CAN or camera."""
import sys, tempfile, threading, secrets
from pathlib import Path
from http.server import ThreadingHTTPServer
sys.argv.append('--offline')
from combined import W, C, Combined
from core import LIMITS
from web_control import Bridge, handler

class Fake:
    limits=None
    def prepare_control(self,pct,emit):
        assert pct==5
        self.limits=LIMITS.copy()
        print('MOCK PREPARED',flush=True)
        return self.limits

app=W.QApplication([])
win=Combined()
win.timer.stop()
while win.busy:
    app.processEvents()
tmp=tempfile.TemporaryDirectory()
win.logdir=Path(tmp.name)
win.clean()
win.session_readonly=False
win.arm=Fake()
win.sharing=False
win.probe.check=lambda arm:''
win.sync()
win.off_button.setEnabled(True)
win.show()
bridge=Bridge(win,threading.Event())
prefix='/'+secrets.token_urlsafe(16)+'/'
server=ThreadingHTTPServer(('127.0.0.1',8798),handler(bridge,prefix,8798))
threading.Thread(target=server.serve_forever,daemon=True).start()
print('http://localhost:8798'+prefix,flush=True)
C.QTimer.singleShot(25000,app.quit)
app.exec_()
