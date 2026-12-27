from pathlib import Path
s=Path('../CamCompare/livecore.py').read_text()
s=s.replace(" if c['regime']!='Clean':", """ if rng is not None:return pool.submit(decode,out,key,q.copy(),dict(c),rgb,z)
 return decode(out,key,q,c,rgb,z)
def decode(out,key,q,c,rgb,z):
 if c['regime']!='Clean':""")
s=s.replace(' if fast:path=shorten(path)',' path=motion.modify(path,u,mode)')
s=s.replace(' regime=jobs',""" mode=jobs[lane][1];result['mode']=mode
 lag=12 if mode in ('Async','Combo') else 0
 regime=jobs""")
s=s.replace('  for t in np.arange(1,n+1)/n:',"""  if mode in ('Ruckig','Combo') and n>=300:
   seq=motion.segment(q0,q1)
   if len(seq)<n:
    for j,(q,v) in enumerate(seq):
     f=(j+1)/len(seq)
     yield from step('return',np.array(q),opening*(1-10*f**3+15*f**4-6*f**5),np.array(v))
    return
  for t in np.arange(1,n+1)/n:""")
s=s.replace("     obs=sense(d,'servo'+str(len(rec['updates'])),actual[:6],None,c)", """     capture=i
     measured=sense(d,'servo'+str(len(rec['updates'])),actual[:6],lag or None,c)
    if i-lag in (start,start+48,start+88):
     if i-capture!=lag or lag>18:raise ValueError('stale observation')
     ready=not lag or measured.done()
     obs=measured.result(timeout=1) if lag else measured""")
s=s.replace("append(dict(obs=","append(dict(frame=capture,applied=i,ready=ready,obs=")
s=s.replace("  if training:finished[lane]=rec","  if training:finished[lane]=rec")
s=s.replace("targets=[];qs=[]","targets=[];velocity=[];qs=[]").replace("targets.append(q);","targets.append(q);velocity.append(v);").replace("target=targets,phase","target=targets,velocity=velocity,phase")
Path('livecore.py').write_text(s)
