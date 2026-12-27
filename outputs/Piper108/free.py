import cv2,numpy as np,json
import fusion as f
def vacancy(rgb,z,T,box,c,im,out):
 # Map visible red surfaces to the tray frame, in millimetres.
 K=np.array([911.16,911.176,657.291,373.834])
 c['yaw']=box['yaw']
 center=np.array([box['x'],box['y']])
 a=np.deg2rad(box['yaw']);rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
 m=np.zeros(z.shape,np.uint8);cv2.fillConvexPoly(m,np.int32(box['uv']),1)
 red=(rgb[:,:,0]>rgb[:,:,1].astype(float)*1.35)&(rgb[:,:,0]>rgb[:,:,2].astype(float)*1.35)&(rgb[:,:,0]>65)
 j,i=np.where((m>0)&red&(z>.12)&(z<1))
 pts=T[:3,3]*1000+f.rays(np.c_[i,j],K)*z[j,i,None]*1000
 cloud=(pts[(pts[:,2]>-9)&(pts[:,2]<60),:2]-center)@rot
 used=(np.array(c['used']).reshape(-1,2)*1000-center)@rot
 half=np.array([box['length'],box['width']])/2-3
 candidates=[]
 for y in (-1,0,1):
  for x in (-1,0,1):
   base=np.array([x*39,y*26])
   if len(used) and np.min(abs(used-base).max(1))<17:continue
   for dx in (-4,0,4):
    for dy in (-1,0,1):
     p=base+[dx,dy]
     if min(half-abs(p))<13:continue
     gap=np.partition(abs(cloud-p).max(1),9)[9] if len(cloud)>10 else 99
     if len(used):gap=min(gap,np.min(abs(used-p).max(1))-11)
     score=min(gap,14)-.24*(abs(dx)+abs(dy))-.18*(y+1)-.05*(x+1)
     candidates.append((float(score),float(gap),p))
 if not candidates:raise ValueError('no destination')
 _,gap,p=max(candidates,key=lambda q:q[0])
 goal=center+rot@p
 im[(m>0)&red]=[0,110,240]
 uv=f.proj([goal],-15,K)[0].astype(int)
 cv2.drawMarker(im,uv,(0,255,0),0,32,4)
 cv2.putText(im,'RGB-D   free target   |   pick '+str(c['k']+1),(28,54),0,1,(255,255,255),2)
 cv2.imwrite(str(out/'free.jpg'),im)
 (out/'free.json').write_text(json.dumps(dict(points=len(cloud),goal=goal.tolist(),gap=gap,local=p.tolist())))
 if gap<9:raise ValueError('no clear landing area')
 return goal/1000
