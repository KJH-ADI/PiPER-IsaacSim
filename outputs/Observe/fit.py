import sys,os
sys.path.insert(0,os.path.abspath("../WristTest"))
from check import *
def candidates(rgb):
 m=(rgb[:,:,2]>190)
 cs=cv2.findContours(m.astype("uint8"),0,2)[0]
 return [None,max(cs,key=cv2.contourArea,default=None)]
B=h/'box'
origin=T[:3,3]*1000
floor=-18.169
def rays(uv,K):
 return np.c_[(uv+.5-K[2:])/K[:2],np.ones(len(uv))]@T[:3,:3].T
def proj(xy,Z,K):
 p=(np.c_[xy,np.full(len(xy),Z)]-origin)@T[:3,:3]
 return p[:,:2]/p[:,2:]*K[:2]+K[2:]-.5
def plane(uv,Z,K):
 r=rays(uv,K)
 return (origin+r*((Z-origin[2])/r[:,2:]))[:,:2]
def fit(xy,Z,K):
 (x,y),(l,w),a=cv2.minAreaRect(xy.astype('f'))
 if w>l:l,w,a=w,l,a+90
 if not (65<l<270 and 35<w<180):return
 a=(a+90)%180-90
 pts=cv2.boxPoints(((x,y),(l,w),a))
 return dict(x=x,y=y,length=l,width=w,yaw=a,height=Z-floor,uv=proj(pts,Z,K).tolist(),center=proj([[x,y]],Z,K)[0].tolist())
def run(rgb,z,K):
 K=np.array(K)
 j,i=np.where((z[::2,::2]>.15)&(z[::2,::2]<.9));i*=2;j*=2
 pts=origin+rays(np.c_[i,j],K)*z[j,i,None]*1000
 base=np.median(pts[:,2]);dz=pts[:,2]-base
 valid=(dz>12)&(dz<95)
 m=np.zeros(z.shape,'uint8');m[j[valid],i[valid]]=1
 n,l,stats,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9),'uint8')))
 depth=None
 for k in np.argsort(-stats[1:,4])+1:
  if stats[k,4]<2500:break
  keep=valid&(l[j,i]==k)
  top=np.percentile(dz[keep],96)
  xy=pts[keep&(dz>top*.45),:2]
  if len(xy)<250:continue
  counts,_,_=np.histogram2d(*xy.T,bins=40)
  from scipy.spatial import cKDTree
  xy=xy[cKDTree(xy).query_ball_point(xy,4,return_length=True)>9]
  if len(xy)<200:continue
  depth=fit(xy,base+top,K)
  if depth:break
 col=fus=None
 c=candidates(rgb)[1]
 if c is not None:
  poly=cv2.approxPolyDP(c,8,True).reshape(-1,2)
  def rect(Z):
   opts=[]
   for k in range(len(poly)):
    uv=np.roll(poly,k,axis=0)[:4]
    if len(uv)<4:continue
    xy=plane(uv,Z,K)
    r=fit(xy,Z,K)
    if r:
     loss=np.linalg.norm(xy[0]+xy[2]-xy[1]-xy[3])+abs(np.linalg.norm(xy[0]-xy[2])-np.linalg.norm(xy[1]-xy[3]))
     if loss<22:opts.append((loss,r))
   if opts:return min(opts,key=lambda o:o[0])[1]
  col=rect(floor+40)
  a=np.zeros_like(m);cv2.drawContours(a,[c],-1,1,-1)
  heights=dz[valid&(a[j,i]>0)]
  if len(heights)>300:fus=rect(base+np.percentile(heights,96))
 return [col,depth,fus]
if __name__=='__main__':
 print(run(*real(B/'test.npz')))
