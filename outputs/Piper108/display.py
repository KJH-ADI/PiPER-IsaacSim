import gi
gi.require_version('Gtk','3.0')
from gi.repository import Gtk,GLib,GdkPixbuf
from pathlib import Path
import json
w=Gtk.Window(title="Isaac Sim   •   PiPER   |   81개 배치 비교  •  왼쪽 경로 연결   오른쪽 완만한 복귀")
w.connect('destroy',Gtk.main_quit)
v=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=8);v.set_border_width(14);w.add(v)
label=Gtk.Label();v.add(label)
bar=Gtk.ProgressBar();v.add(bar)
g=Gtk.Grid(column_spacing=6,row_spacing=6);v.add(g)
imgs=[Gtk.Image() for i in range(4)]
for i,img in enumerate(imgs):g.attach(img,i%2,i//2,1,1)
foot=Gtk.Label();v.add(foot)
def refresh():
 try:
  s=json.loads(Path('status.json').read_text())
  s["msg"]=s["msg"].replace("/108","/81");s["foot"]=s["foot"].replace("/216","/162");s["p"]=min(1.,len(list(Path().glob("run???.json")))/81)
  if Path("complete").exists():s.update(p=1.,msg="162회 검증 완료   |   마지막 저장 화면",foot="Piper108   ·   results.csv 및 README.md 참조")
  label.set_markup('<big><b>'+s['msg']+'</b></big>');bar.set_fraction(s['p'])
  foot.set_text(s['foot'])
  for i,p in enumerate(s['files']):
   if Path(p).exists():imgs[i].set_from_pixbuf(GdkPixbuf.Pixbuf.new_from_file_at_scale(p,544,306,True))
 except Exception as e:print(e,flush=True)
 return True
refresh();GLib.timeout_add(400,refresh);w.show_all();Gtk.main()
