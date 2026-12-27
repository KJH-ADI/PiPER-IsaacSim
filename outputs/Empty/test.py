from calibrate import *
w=ik.fk(np.deg2rad([-7.985,25.043,-30.513,0,51.567,0]))@T
im=cv2.imread(str(here.parent/'Views'/'cross.png'),0)
_,labels,_,ct=cv2.connectedComponentsWithStats((im<55).astype('uint8'))
meas=np.array([ct[labels[y,x]] for x,y in [(589,190),(422,365),(807,331),(642,546)]])
for a in [oldcenters,newcenters]:print((pixels(a)[ids]-meas).round(2))
