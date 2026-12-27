from league_score import *
def check(s):
 xyz=s[:,:,:3,None].transpose(0,1,3,2)+corners@R.from_quat(s[:,:,[4,5,6,3]].reshape(-1,4)).as_matrix().transpose(0,2,1).reshape(len(s),s.shape[1],3,3)
 xy=np.array(box['dims'][:2])/2-.003
 z0=-.01816883
 def test(p):
  return ((abs((p[...,:2]-box['xy'])@rot)<xy).all(-1)&(p[...,2]>z0+.001)&(p[...,2]<z0+box['dims'][2])).all()
 return [test(s[:,:,:3]),test(xyz),inside(s).all()]
out=[]
for r in csv.DictReader(open('validation.csv')):
 d=Path(r['run']);s=np.array([json.load(open(d/'result.json'))['final']]);z=np.load(d/'motion.npz')['settle'][-120:]
 out.append([d.name,r['method'],*map(int,check(s)),*map(int,check(np.concatenate([z,s])))])
with open('placement_review.csv','w') as f:
 w=csv.writer(f);w.writerow(['run','method','center_final','corners_final','strict_final','center_window','corners_window','strict_window']);w.writerows(out)
for m in ['PPO','SAC','Mix']:print(m,np.sum([r[2:] for r in out if r[1]==m],axis=0))
