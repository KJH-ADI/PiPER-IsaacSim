import gi
gi.require_version('Gtk','3.0')
from gi.repository import Gtk,GLib,GdkPixbuf
from pathlib import Path
import json
w=Gtk.Window(title="Isaac Sim   •   PiPER   |   카메라 오차 비교  ·  Geo   Servo   PPO   SAC")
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
  label.set_markup('<big><b>'+s['msg']+'</b></big>');bar.set_fraction(s['p'])
  foot.set_text(s['foot'])
  for i,p in enumerate(s['files']):
   if Path(p).exists():imgs[i].set_from_pixbuf(GdkPixbuf.Pixbuf.new_from_file_at_scale(p,544,306,True))
 except Exception:pass
 return True
refresh();GLib.timeout_add(400,refresh);w.show_all();Gtk.main()
