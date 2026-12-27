"""Only RGB, axial depth and calibrated wrist pose enter this module. SI units."""
import numpy as np,cv2
cv2.setNumThreads(2)
def infer(rgb,z,T,K):
 fx,fy,cx,cy=K
 v,u=np.ogrid[:z.shape[0],:z.shape[1]]
 x=(u+.5-cx)/fx;y=(v+.5-cy)/fy
 # Horizontal table. Robust height from majority of valid rays.
 w=T[2,3]+z*(T[2,0]*x+T[2,1]*y+T[2,2])
 valid=np.isfinite(z)&(z>.145)
 floor=np.median(w[valid]); h=w-floor
 sat=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)[:,:,1]>130
 high=valid&(h>.005)&(h<.095)
 def fit(mask):
  blobs,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  for b in sorted(blobs,key=cv2.contourArea,reverse=True):
   if cv2.contourArea(b)<80:break
   l,t,a,c=cv2.boundingRect(b)
   crop=np.s_[t:t+c,l:l+a]
   m=mask[crop]&high[crop]
   if m.sum()<75:continue
   heights=h[crop][m]
   top=np.percentile(heights,82)
   top=np.median(heights[np.abs(heights-top)<.002])
   j,i=np.where(m&(abs(h[crop]-top)<.0015))
   if len(i)<65:continue
   rays=np.column_stack((x[0,i+l],y[j+t,0],np.ones(len(i))))@T[:3,:3].T
   pts=T[:3,3]+rays*((floor+top-T[2,3])/rays[:,2,None])
   rect=cv2.minAreaRect(np.ascontiguousarray(pts[:,:2],dtype='f'))
   (px,py),(a,c),yaw=rect
   if min(a,c)<.65*max(a,c) or abs((a+c)/2-top)>.36*top:continue
   return dict(center=[px,py,floor+top/2],size=(a+c)/2,yaw=yaw%90,height=top)
 color=fit(sat&valid)
 depth=fit(high)
 # Favor geometry when saturation is absent. Use height as independent side measurement.
 fused=None
 if depth or color:
  fused=(depth or color).copy()
  if color and depth and np.linalg.norm(np.subtract(color['center'],depth['center']))<.004:
   fused['center']=np.mean([color['center'],depth['center']],axis=0).tolist()
   fused['yaw']=(depth['yaw']+.5*((color['yaw']-depth['yaw']+45)%90-45))%90
  fused['size']=.5*(fused['size']+fused['height'])
 height_fit=None if not depth else dict(depth,size=(depth["size"]+depth["height"])/2)
 return [color,depth,fused,height_fit]
