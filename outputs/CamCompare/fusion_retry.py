import fusion as f
import numpy as np,cv2
def run(rgb,z,K,pose):
 for threshold in [190,175,205,160]:
  def contour(rgb):
   m=(rgb[:,:,2]>threshold)&(rgb[:,:,1]>130)
   cs=cv2.findContours(m.astype('uint8'),0,2)[0]
   return [None,max(cs,key=cv2.contourArea,default=None)]
  orig=f.candidates
  try:
   if threshold!=190:f.candidates=contour
   box=f.run(rgb,z,K,pose)
  finally:f.candidates=orig
  if box:
   box['threshold']=threshold
   return box
