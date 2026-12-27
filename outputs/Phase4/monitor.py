import gi,json
gi.require_version('Gtk','3.0')
from gi.repository import Gtk,GLib,GdkPixbuf
from pathlib import Path
w=Gtk.Window(title='Phase 4  |  PiPER · 잔차 강화학습 및 PhysX 평가')
w.set_border_width(14)
box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=9);w.add(box)
def label(t):
 l=Gtk.Label(label=t,xalign=0);box.add(l);return l
label('01    XY 보정 학습   ·   Isaac Sim 관측 기록   /   오차는 학습용 정렬 환경 기준')
bars={}
for name in ['PPO','SAC','PhysX']:
 b=Gtk.ProgressBar();b.set_show_text(True);box.add(b);bars[name]=b
label('02    새 배치 시험   ·   각 방식 9회   /   성공은 상자 내부 1초 정착 기준')
scores=[label('') for _ in range(4)]
desc=label('상자 인식 대기')
pic=Gtk.Image();box.add(pic)
def tick():
 try:
  for name in ['PPO','SAC']:
   f=Path(name+'.json')
   s=json.loads(f.read_text()) if f.exists() else dict(n=0,err=0)
   bars[name].set_fraction(s['n']/24576)
   bars[name].set_text(f"{name}    {s['n']:,} / 24,576    "+(f"  학습용 정렬 오차 {s['err']:.3f} mm" if s['n'] else ' 대기 중'))
  files=sorted(Path('trials').glob('*/result.json'),key=lambda p:p.stat().st_mtime)
  data=[json.loads(p.read_text()) for p in files]
  bars['PhysX'].set_fraction(len(data)/36);bars['PhysX'].set_text(f'Isaac Sim   |   {len(data)} / 36')
  for l,m,title in zip(scores,['geo','servo','ppo','sac'],['기하학 제어','비주얼 서보','잔차 PPO','잔차 SAC']):
   a=[r for r in data if r['group']==m]
   l.set_text(f"{title}　　성공 {sum(r['success'] for r in a)} / 완료 {len(a)}")
  if files:
   d=files[-1].parent
   k=Path('selected')
   if k.exists() and k.read_text().strip():d=Path(k.read_text().strip())
   r=json.loads((d/'result.json').read_text())
   desc.set_text(f"회차 {r['scene']}   |   {r['group'].upper()}   ·   RGB-D 상자 인식   /   "+('배치 성공' if r['success'] else '실패'))
   if (d/'tray_estimate.png').exists():pic.set_from_pixbuf(GdkPixbuf.Pixbuf.new_from_file_at_scale(str(d/'tray_estimate.png'),576,324,True))
 except (OSError,ValueError,GLib.Error):pass
 return True
w.connect('destroy',Gtk.main_quit);tick();w.show_all();w.present();GLib.timeout_add(450,tick);Gtk.main()
