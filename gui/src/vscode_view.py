"""VS Code F5: mirror a running local GUI or render a Qt receiver offscreen."""
import os, sys, threading, time
from queue import Queue
from pathlib import Path
import json, socket, errno
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import local_view as view

simulation = sys.argv[1:] == ['--simulation']
if not simulation and sys.argv[1:] != ['--live']:
    raise SystemExit('Choose --live or --simulation')
view.PORT = 8744 if simulation else 8743
session=Path('/run/user')/str(os.getuid())/'piper-v4-browser.json'
try:
    server = view.ThreadingHTTPServer(('127.0.0.1', view.PORT), view.View)
except OSError as exc:
    if simulation or exc.errno != errno.EADDRINUSE or not session.exists():
        raise
    info=json.loads(session.read_text())
    proc=Path('/proc')/str(info['pid'])
    if (proc/'cwd').resolve()!=Path.cwd() or b'vscode_view.py' not in (proc/'cmdline').read_bytes().split(b'\0'):
        raise
    print('PIPER_READY '+info['url'],flush=True)
    print('실행 중인 서버에 연결 · 이 창을 닫아도 기존 서버는 유지됩니다.',flush=True)
    sys.stdin.buffer.read()
    sys.exit(0)
stop = threading.Event()

def wait_for_exit():
    while sys.stdin.buffer.read(1):
        pass
    stop.set()

def serve(label):
    view.PAGE = view.PAGE.replace('보기 전용'.encode(), label.encode())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=wait_for_exit, daemon=True).start()
    print(f'PIPER_READY http://localhost:{view.PORT}{view.prefix}',flush=True)

def run():
    if not simulation:
        display = os.environ.copy()
        try:
            view.target()
        except RuntimeError:
            for key in ('DISPLAY','XAUTHORITY'):
                os.environ[key] = display[key]
        else:
            next(view.stream)
            serve('기존 창 · 보기 전용')
            stop.wait()
            return
    sys.argv[1:] = ['--offline'] if simulation else ['--monitor']
    from combined import Combined, W, C, V1
    app = W.QApplication([])
    app.setStyle('Fusion')
    app.setStyleSheet((V1/'style.qss').read_text())
    win = Combined()
    win.show()
    if not simulation and not win.arm:
        raise SystemExit('장치 수신 실패 · CAN 연결 확인 또는 자동 모의 선택')
    if not simulation:
        from web_control import Bridge, handler
        bridge=Bridge(win,stop)
        server.RequestHandlerClass=handler(bridge,view.prefix,view.PORT)
        with open(session,'w',opener=lambda path,flags:os.open(path,flags|os.O_NOFOLLOW,0o600)) as fp:
            json.dump(dict(pid=os.getpid(),url=f'http://localhost:{view.PORT}{view.prefix}'),fp)
        serve('실물 제어')
        app.exec_()
        return
    assert win.session_readonly
    requests = Queue(maxsize=1)
    def render():
        if stop.is_set():
            win.close()
            app.quit()
            return
        try:
            response = requests.get_nowait()
        except Empty:
            return
        buf=C.QBuffer()
        buf.open(C.QIODevice.WriteOnly)
        win.grab().save(buf,'JPEG',84)
        response.put(bytes(buf.data()))
    def images():
        while True:
            response=Queue()
            requests.put(response,timeout=2)
            yield response.get(timeout=2)
    view.stream=images()
    timer=C.QTimer()
    timer.timeout.connect(render)
    timer.start(35)
    if simulation:
        def start():
            if win.auto_preview.isEnabled():
                win.auto_preview.click()
            elif win.busy:
                C.QTimer.singleShot(150,start)
        if not win.busy and win.data is not None:
            win.detect(initial=True)
        C.QTimer.singleShot(300,start)
    serve('저장 영상 · 자동 모의' if simulation else '카메라 · 관절 수신 전용')
    app.exec_()

try:
    run()
finally:
    if not simulation and session.exists() and json.loads(session.read_text())['pid']==os.getpid():
        session.unlink()
    server.server_close()
