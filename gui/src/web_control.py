"""Loopback bridge for a private Qt session. Only named actions, no desktop input."""
import base64, json, queue, secrets, threading, time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from env import W, C

BUTTONS = ('off_button ready stop capture find calc switch advanced query jawprep arm_only '
           'auto_preview rehearse sim_reset manual cycle_button recheck verify').split()
FIELDS = ['long_speed','work_speed','speed','reference_xy']
PAGE = Path(__file__).with_name('web_control.html').read_bytes()

class Bridge:
    def __init__(self, win, stop):
        self.win, self.stop = win, stop
        self.jobs = queue.Queue(maxsize=6)
        self.dialog = None
        self.generation = secrets.token_hex(12)
        self.tokens = {}
        self.last = 0
        self.timer = C.QTimer(win)
        self.timer.timeout.connect(self.tick)
        self.timer.start(30)
        self.owner = None
        self.pending = False
        self.permit = win.permit
        win.permit = lambda: time.monotonic()-self.last < 2 and self.permit()

    def modal(self):
        dlg = W.QApplication.activeModalWidget()
        if dlg is not self.dialog:
            self.dialog = dlg
            self.generation = secrets.token_hex(12)
            self.tokens.clear()
        return dlg

    def controls(self):
        win = self.win
        return {name: getattr(win,name) for name in BUTTONS+FIELDS
                if getattr(win,name).isVisible() and getattr(win,name).isEnabled()}

    def snapshot(self, client):
        now = time.monotonic()
        dlg = self.modal()
        if self.owner is None or (now-self.last>5 and not win_busy(self.win) and not dlg):
            self.owner = client
        active = self.owner == client
        if active:
            self.last = now
        win = self.win
        buf=C.QBuffer()
        buf.open(C.QIODevice.WriteOnly)
        win.grab().save(buf,'JPEG',82)
        result=dict(img=base64.b64encode(bytes(buf.data())).decode(), buttons={}, active=active,
                    status=win.status.text(), busy=win.busy, step=win.step,
                    info=win.off_button.toolTip() if not win.off_button.isEnabled() else '')
        if not active:
            return result
        self.tokens={k:v for k,v in self.tokens.items() if v[0]>now}
        token=secrets.token_urlsafe(16)
        result['token']=token
        if dlg:
            if not isinstance(dlg,W.QMessageBox):
                result['status']='별도 대화상자 확인 필요'
                return result
            result['dialog']=dict(id=self.generation,title=dlg.windowTitle(),
                text=dlg.text()+'\n'+dlg.informativeText(),
                yes=bool(dlg.button(W.QMessageBox.Yes)))
        else:
            for key,widget in self.controls().items():
                p=widget.mapTo(win,C.QPoint(0,0))
                item=dict(rect=[p.x()/win.width(),p.y()/win.height(),widget.width()/win.width(),widget.height()/win.height()])
                if key in FIELDS:
                    if key=='reference_xy':
                        item['value']=widget.text()
                    else:
                        item['options']=[widget.itemText(i) for i in range(widget.count())]
                        item['index']=widget.currentIndex()
                    item['label']=key
                else:
                    item['label']=widget.text()
                result['buttons'][key]=item
        self.tokens[token]=(now+1.8,self.generation,win.step,dict((k,v['label']) for k,v in result['buttons'].items()))
        return result

    def act(self, client, data):
        dlg=self.modal()
        win=self.win
        name=data.get('key')
        if not isinstance(name,str):
            return False
        if name=='stop' and win.stop.isEnabled() and win.stop.isVisible():
            win.stop.click()
            return True
        if client!=self.owner or self.pending:
            return False
        rec=self.tokens.pop(str(data.get('token')),None)
        if not rec or rec[0]<time.monotonic() or rec[1]!=self.generation or rec[2]!=win.step:
            return False
        self.tokens.clear()
        if dlg:
            if not isinstance(dlg,W.QMessageBox) or data.get('dialog')!=self.generation:
                return False
            codes={'yes':W.QMessageBox.Yes,'no':W.QMessageBox.No,'ok':W.QMessageBox.Ok}
            if name not in codes: return False
            button=dlg.button(codes[name])
            if not button or not button.isEnabled(): return False
            button.click()
            return True
        widget=self.controls().get(name)
        if not widget or name not in rec[3]: return False
        if name=='reference_xy':
            value=data.get('value')
            if not isinstance(value,str) or len(value)>48: return False
            widget.setText(value)
        elif name in FIELDS:
            index=data.get('value')
            if type(index)!=int or not 0<=index<widget.count(): return False
            widget.setCurrentIndex(index)
        else:
            if widget.text()!=rec[3][name]: return False
            # Let this timer return before the button starts Qt's modal event loop.
            self.pending=True
            def click():
                self.pending=False
                if not self.modal() and widget.isVisible() and widget.isEnabled() and rec[0]>time.monotonic():
                    widget.click()
            C.QTimer.singleShot(0,click)
        return True

    def tick(self):
        if self.stop.is_set():
            if self.modal(): self.dialog.reject()
            elif not self.win.busy and self.win.close(): W.QApplication.quit()
            return
        if self.modal() and time.monotonic()-self.last>4:
            self.dialog.reject()
            self.modal()
        try: expire,client,data,response=self.jobs.get_nowait()
        except queue.Empty: return
        if expire<time.monotonic(): return
        try:
            if data is None:
                response.put(self.snapshot(client))
            else:
                response.put(dict(ok=self.act(client,data)))
        except Exception:
            import traceback
            traceback.print_exc()
            response.put(dict(ok=False))

def win_busy(win):
    return win.busy or bool(win.step and win.view.carried)

def handler(bridge, prefix, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def allowed(self):
            return self.headers.get('Host') in (f'localhost:{port}',f'127.0.0.1:{port}')
        def reply(self,content,mime):
            self.send_response(200)
            for k,v in [('Content-Type',mime),('Content-Length',str(len(content))),('Cache-Control','no-store'),
                        ('X-Frame-Options','DENY'),('Referrer-Policy','no-referrer'),('X-Content-Type-Options','nosniff'),
                        ('Content-Security-Policy',"default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")]:
                self.send_header(k,v)
            self.end_headers()
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass
        def do_GET(self):
            if not self.allowed() or self.path!=prefix: return self.send_error(404)
            self.reply(PAGE,'text/html; charset=utf-8')
        def do_POST(self):
            client=self.headers.get('X-Piper-Client','')
            if (not self.allowed() or self.path!=prefix+'api' or
                self.headers.get('Origin')!='http://'+self.headers['Host'] or
                self.headers.get('Content-Type')!='application/json' or not 16<=len(client)<=64):
                return self.send_error(403)
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=1024: return self.send_error(400)
                data=json.loads(self.rfile.read(n))
                if data is not None and not isinstance(data,dict): return self.send_error(400)
                response=queue.Queue(1)
                bridge.jobs.put_nowait((time.monotonic()+.8,client,data,response))
                result=response.get(timeout=1.2)
                self.reply(json.dumps(result).encode(),'application/json')
            except (ValueError,queue.Empty,queue.Full):
                self.send_error(503)
    return Handler
