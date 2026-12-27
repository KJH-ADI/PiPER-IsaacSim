from PIL import Image,ImageFont,ImageDraw
from pathlib import Path
import numpy as np,json
h=Path(__file__).resolve().parent
(h/'panels').mkdir(exist_ok=True)
cal=np.load(h/'data/camera.npz')
T=cal['T'];fx,fy,cx,cy=cal['K']
def pixel(p):
 x,y,z=T[:3,:3].T@(p-T[:3,3])
 return (fx*x/z+cx,fy*y/z+cy)
def font(n):
 return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',n,index=1)
mint='#5bf3ce';white='#f6fbff';gray='#accaeb'
for i,pair in enumerate(json.loads((h/'predictions.json').read_text())):
 rgb=Image.fromarray(np.load(h/'data'/f'{i:02}.npz')['rgb'])
 for noise,preds in enumerate(pair):
  im=Image.new('RGB',(1280,1140),'#102238');d=ImageDraw.Draw(im)
  def label(x,y,t,n=33,c=white):d.text((x,y),t,font=font(n),fill=c,anchor='lm')
  frame=rgb.copy()
  g=ImageDraw.Draw(frame)
  r=preds[3]
  if r:
   a=np.deg2rad(r['yaw']);b=r['size']/2
   u=np.array([np.cos(a),np.sin(a),0])*b;v=np.array([-np.sin(a),np.cos(a),0])*b
   top=np.array(r['center'])+[0,0,r['height']/2]
   q=[pixel(top+j) for j in [u+v,u-v,-u-v,-u+v,u+v]]
   g.line(q,mint,width=4)
   x,y=pixel(top);g.line((x-9,y,x+9,y),white,3);g.line((x,y-9,x,y+9),white,3)
   g.rounded_rectangle((x+78,y-30,x+260,y+30),10,'#102238')
   g.text((x+90,y),f"{2*b*1000:.1f} mm",mint,font(31),anchor='lm')
  im.paste(frame,(0,78))
  label(32,37,f'손목 카메라    /    {i+1:02}  ·  60',37)
  label(858,37,'깊이 노이즈 추가' if noise else '기본 영상',32,gray)
  label(32,842,'추정 방식',30,gray);label(365,842,'중심 X, Y, Z  (mm)',30,gray);label(880,842,'한 변',30,gray);label(1100,842,'회전각',30,gray)
  for j,k in enumerate([0,1,2,3]):
   r=preds[k];c=mint if k==3 else white;y=909+62*j
   label(32,y,['색상 후보 + 깊이','깊이 윗면','색상 + 깊이 융합','깊이 윗면 + 높이'][k],33,c)
   if r:
    label(365,y,'  /  '.join(f'{v*1000:.1f}' for v in r['center']),33,c)
    label(880,y,f"{r['size']*1000:.1f} mm",33,c);label(1100,y,f"{r['yaw']:.1f}°",33,c)
   else:label(365,y,'검출 없음',31,'#ffae78')
  im.save(h/'panels'/f'{i:02}_{noise}.png',compress_level=2)
