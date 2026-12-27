from pxr import Gf,Usd
from math import cos,sin,radians
def apply(s,b,time=Usd.TimeCode.Default()):
 x,y=b['xy'];l,w,h=b['dims'];a=radians(b['angle']);z=-.018168829388296863
 f=.003
 for key,u,v,d,sc in [('Bottom',0,0,f/2,(l,w,f)),('XM',-(l-f)/2,0,(h+f)/2,(f,w,h-f)),('XP',(l-f)/2,0,(h+f)/2,(f,w,h-f)),('YM',0,-(w-f)/2,(h+f)/2,(l-2*f,f,h-f)),('YP',0,(w-f)/2,(h+f)/2,(l-2*f,f,h-f))]:
  p=s.GetPrimAtPath('/World/Box/'+key)
  for k,val in [('xformOp:translate',Gf.Vec3d(x+cos(a)*u-sin(a)*v,y+sin(a)*u+cos(a)*v,z+d)),('xformOp:rotateZ',b['angle']),('xformOp:scale',Gf.Vec3f(*sc)),('primvars:displayColor',[Gf.Vec3f(*b['color'])])]:p.GetAttribute(k).Set(val,time)
