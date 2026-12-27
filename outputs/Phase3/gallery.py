from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json
boxes=json.load(open('boxes.json'))
im=Image.new('RGB',(1200,3*257),'#122638')
d=ImageDraw.Draw(im)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
for i,name in enumerate(dict.fromkeys(b['name'] for b in boxes)):
 j=next(j for j,b in enumerate(boxes) if b['name']==name)
 c=json.load(open(f'runs/{j+1:02}/measured.json'))
 x=(i%3)*400;y=i//3*257
 a=Image.open(f'outlines/{j:02}.png')
 im.paste(a.crop((290,0,1280,545)).resize((396,218)),(x,y))
 d.text((x+12,y+227),f"{j+1:02}   {name.upper()}    {c['edges'][0]*1000:.0f} x {c['edges'][1]*1000:.0f} mm    {c['tray_angle']:+.1f}°",font=font,fill='white')
im.save('gallery.jpg',quality=95)
