"""Read-only localhost viewer for the running PiPER Qt window on X11."""
import ctypes as c
import io, os, re, sys, time, subprocess, secrets, threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from PIL import Image

ROOT = Path(__file__).resolve().parent
PORT = 8742

def target():
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = (proc/'cmdline').read_bytes().split(b'\0')
            if not Path(os.fsdecode(args[0])).name.startswith('python') or bytes(ROOT/'combined.py') not in args:
                continue
            env = dict(x.split(b'=',1) for x in (proc/'environ').read_bytes().split(b'\0') if b'=' in x)
            if not env.get(b'DISPLAY',b'').startswith(b':'):
                continue
            for key in ('DISPLAY','XAUTHORITY'):
                if key.encode() in env:
                    os.environ[key] = os.fsdecode(env[key.encode()])
            tree = subprocess.check_output(['xwininfo','-root','-tree'],timeout=3).decode(errors='replace')
            for wid in re.findall(r'(?m)^\s*(0x\w+) "PiPER V4[^"]*실물[^"]*"',tree):
                val = subprocess.check_output(['xprop','-id',wid,'_NET_WM_PID'],timeout=2).decode()
                if val.strip().endswith('= '+proc.name):
                    return int(wid,16)
        except (OSError,subprocess.SubprocessError):
            continue
    raise RuntimeError('PiPER V4 GUI 창을 찾지 못했습니다.')

def frames():
    wid = target()
    x, comp = c.CDLL('libX11.so.6'), c.CDLL('libXcomposite.so.1')
    P,U,I = c.c_void_p,c.c_ulong,c.c_int
    class XImage(c.Structure):
        _fields_ = [(name,I) for name in ('width','height','offset','format')] + [('data',P)] + [(name,I) for name in ('order','unit','bits','pad','depth','stride','bpp')]
    def bind(lib,name,result,*args):
        fn=getattr(lib,name)
        fn.argtypes,fn.restype=args,result
        return fn
    d=bind(x,'XOpenDisplay',P,c.c_char_p)(None)
    if not d: raise RuntimeError('X display unavailable')
    bind(comp,'XCompositeRedirectWindow',None,P,U,I)(d,wid,0)
    name=bind(comp,'XCompositeNameWindowPixmap',U,P,U)
    geom=bind(x,'XGetGeometry',I,P,U,c.POINTER(U),*[c.POINTER(I)]*6)
    grab=bind(x,'XGetImage',c.POINTER(XImage),P,U,I,I,I,I,U,I)
    destroy=bind(x,'XDestroyImage',I,c.POINTER(XImage))
    release=bind(x,'XFreePixmap',I,P,U)
    while True:
        pix=name(d,wid)
        root=U()
        a=[I() for _ in range(6)]
        try:
            if not geom(d,pix,c.byref(root),*[c.byref(n) for n in a]):
                raise RuntimeError('window unavailable')
            w,h=a[2].value,a[3].value
            im=grab(d,pix,0,0,w,h,-1,2)
            if not im: raise RuntimeError('capture failed')
            try:
                raw=im.contents
                if raw.bpp!=32 or raw.order!=0: raise RuntimeError('pixel format')
                img=Image.frombytes('RGB',(w,h),c.string_at(raw.data,raw.stride*h),'raw','BGRX',raw.stride,1)
            finally: destroy(im)
        finally: release(d,pix)
        out=io.BytesIO()
        img.save(out,'JPEG',quality=84,subsampling=0)
        yield out.getvalue()

PAGE="""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PiPER V4 · 화면 보기</title>
<style>body{margin:0;background:#080f18;color:#e9f3ff;font:15px system-ui}header{display:flex;align-items:center;gap:18px;padding:14px 3vw;background:#101e2e}b{color:#5ddac7}span{margin-left:auto}img{display:block;max-width:100%;max-height:calc(100vh - 64px);margin:auto}img[hidden]{display:none}</style>
<header><strong>PiPER V4</strong><b>보기 전용</b><span id="state">연결 중</span></header>
<img hidden alt="리눅스 PiPER 창"><script>
const img=document.querySelector('img'),label=document.querySelector('#state');
let last=0;
async function refresh(){
 try{
 const r=await fetch('frame.jpg',{cache:'no-store',signal:AbortSignal.timeout(2500)});
 if(!r.ok)throw Error();
 const u=URL.createObjectURL(await r.blob()),old=img.src;
 img.src=u;await img.decode();if(old)URL.revokeObjectURL(old);
 last=Date.now();img.hidden=false;label.textContent='화면 수신 '+new Date().toLocaleTimeString('ko-KR');
 }catch{img.hidden=true;label.textContent='연결 끊김 · GUI 확인 필요'}
 setTimeout(refresh,document.hidden?2000:350);
}
setInterval(()=>{if(last && Date.now()-last>3000){img.hidden=true;label.textContent='화면 수신 지연'}},500);
refresh()</script></html>""".encode()
prefix='/'+secrets.token_urlsafe(18)+'/'
lock=threading.Lock()
stream=frames()
class View(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_GET(self):
        if self.headers.get('Host') not in (f'localhost:{PORT}',f'127.0.0.1:{PORT}'):
            return self.send_error(403)
        if self.path==prefix:
            mime,data='text/html; charset=utf-8',PAGE
        elif self.path==prefix+'frame.jpg':
            with lock:
                mime,data='image/jpeg',next(stream)
        else: return self.send_error(404)
        self.send_response(200)
        for k,v in [('Content-Type',mime),('Content-Length',str(len(data))),('Cache-Control','no-store'),('X-Frame-Options','DENY'),('Referrer-Policy','no-referrer'),('Cross-Origin-Resource-Policy','same-origin')]:
            self.send_header(k,v)
        self.end_headers()
        self.wfile.write(data)

if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',PORT),View)
    next(stream)
    print(f'http://localhost:{PORT}'+prefix,flush=True)
    server.serve_forever()
