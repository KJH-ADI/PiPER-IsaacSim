import cv2,numpy as np,sys,json
from pathlib import Path
if len(sys.argv)>1:
 fs=[f'frames/{sys.argv[1]}_{i}.jpg' for i in range(4)]
else:fs=json.load(open('status.json'))['files']
ims=[cv2.resize(cv2.imread(f),(480,270)) for f in fs]
cv2.imwrite('parallel.jpg',np.vstack([np.hstack(ims[:2]),np.hstack(ims[2:])]))
