import cv2,numpy as np,json,sys
from pathlib import Path
sys.path.insert(0,'../Phase1')
from estimate import infer
cam=np.load('tray/camera.npz');T=cam['T'];fx,fy,cx,cy=cam['K']
def detect(j):
 frame=np.load(f'tray/{j:02}.npz');z=frame['z'];rgb=frame['rgb']
 v,u=np.indices(z.shape)
 rays=np.stack([(u+.5-cx)/fx,(v+.5-cy)/fy,np.ones_like(z)],-1)@T[:3,:3].T
 valid=(z>.15)&(z<1)
 pts=T[:3,3]+rays[valid]*z[valid,None]
 floor=np.median(pts[:,2])
 elev=pts[:,2]-floor
 bins=np.round(elev[(elev>.01)&(elev<.18)]*1000).astype(int)
 for b in np.argsort(np.bincount(bins))[::-1][:10]:
  cloud=pts[abs(elev-b/1000)<.0006]
  if len(cloud)<300:continue
  rect=cv2.minAreaRect(cloud[:,:2].copy().astype('f'))
  print(b,len(cloud),rect)
  if min(rect[1])<.05:continue
  center=np.array(rect[0]);rim=np.median(cloud[:,2])
  corners=cv2.boxPoints(rect)
  # Require support along each rim edge, excluding corners and separated fragments.
  def supported(a,c):
   delta=c-a;length=np.linalg.norm(delta);unit=delta/length
   uv=(cloud[:,:2]-a)@np.array([unit,[-unit[1],unit[0]]]).T
   return np.count_nonzero(np.histogram(uv[abs(uv[:,1])<.004,0],bins=10,range=(0,length))[0]>=3)>=6
  if not all(supported(a,c) for a,c in zip(corners,np.roll(corners,1,axis=0))):continue
  if np.min(np.linalg.norm(cloud[:,:2]-center,axis=1))<min(rect[1])*.3:continue
  break
 else:raise ValueError('No rim')
 print(floor,center,rim)
 def px(p):
  a,b,c=T[:3,:3].T@(np.r_[p,rim]-T[:3,3])
  return (round(fx*a/c+cx),round(fy*b/c+cy))
 im=rgb[:,:,::-1].copy()
 cv2.polylines(im,[np.array([px(p) for p in corners])],True,(80,240,50),4)
 cv2.drawMarker(im,px(center),(25,55,230),cv2.MARKER_CROSS,42,5)
 cv2.imwrite(f'outlines/{j:02}.png',im)
 return center,rim,rect
data=Path('upper');camera=np.load(data/'camera.npz')
for j in range(27):
 d=Path('runs')/f'{j+1:02}';d.mkdir(exist_ok=True)
 try:
  center,rim,rect=detect(j)
  p=np.load(data/f'{j:02}.npz')
  obj=infer(p['rgb'],p['z'],camera['T'],camera['K'])[3]
  if not obj:raise ValueError('cube not detected')
  cfg=dict(id=j+1,xy=obj['center'][:2],size=obj['size'],yaw=obj['yaw'],table=obj['center'][2]-obj['height']/2,box=center.tolist(),rim=rim,edges=sorted(rect[1],reverse=True),tray_angle=(rect[2]+(90 if rect[1][0]<rect[1][1] else 0)+90)%180-90,scan=[cam['q'].tolist(),camera['q'].tolist()])
 except ValueError as exc:cfg=dict(id=j+1,error=str(exc))
 (d/'measured.json').write_text(json.dumps(cfg))
