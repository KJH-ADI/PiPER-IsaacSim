import gi,time,numpy as np
gi.require_version('Gtk','3.0')
from gi.repository import Gtk,GdkPixbuf,GLib
from PIL import Image
from pathlib import Path
h=Path(__file__).resolve().parent
w=Gtk.Window(title='PiPER  |  기본 관찰 자세  ·  실물과 Isaac Sim 비교')
row=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=7);w.add(row)
label=Gtk.Label();row.add(label);pic=Gtk.Image();row.add(pic)
ref=Image.open(h/'view_sim.png').convert('RGB').resize((800,450))
def tick():
 with np.load(h.parent/'WristTest/now.npz') as a:
  if time.time()-a['t']>2:label.set_text('카메라 지연 · 마지막 화면');return True
  live=Image.fromarray(a['rgb']).resize((800,450))
 im=Image.new('RGB',(1608,450));im.paste(live);im.paste(ref,(808,0))
 pic.set_from_pixbuf(GdkPixbuf.Pixbuf.new_from_bytes(GLib.Bytes.new(im.tobytes()),GdkPixbuf.Colorspace.RGB,False,8,*im.size,4824))
 label.set_text('왼쪽 손목 D435   ·   실시간  '+time.strftime('%H:%M:%S')+'                                      |                                      Isaac Sim   ·   저장된 관찰 자세 렌더링')
 if not (h/'compare.jpg').exists():im.save(h/'compare.jpg',quality=95)
 return True
w.connect('destroy',Gtk.main_quit);tick();w.show_all();w.present();GLib.timeout_add(350,tick);Gtk.main()
