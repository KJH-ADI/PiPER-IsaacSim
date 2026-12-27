from pathlib import Path
p=Path('livecore.py')
s=p.read_text().replace("z=perturb(rgb,z,key,c['seed'])","if c['regime']!='Clean':z=perturb(rgb,z,key,c['seed']+c['k']*1000000)").replace("c=dict(seed=seed,cal=0,lane=lane,used=[])","regime=jobs[lane][0];result['condition']=regime\n c=dict(seed=seed,cal=0,lane=lane,used=[],regime=regime)")
s=s.replace("offset=np.array(offsets[(seed+k)%5])*.001","offset=np.array(offsets[(seed+k)%5])*.001 if regime in ('Initial','Persistent') else np.zeros(2)")
s=s.replace('if i in (start,start+48,start+88):',"if method!='Geo' and i in (start,start+48,start+88):")
s=s.replace("     delta=np.array(o['center'][:2])-target","     if regime=='Persistent':o['center'][:2]=(np.array(o['center'][:2])-offset).tolist()\n     delta=np.array(o['center'][:2])-target")
s=s.replace("extra=agents[method].act(lane,delta,len(rec['updates'])) if training else predict(method,delta,len(rec['updates']))","extra=learn.action(models[method],delta,len(rec['updates'])) if method in models else np.zeros(2)")
s=s.replace("rec=dict(dest=","rec=dict(bias=offset.tolist(),raw=obj['center'][:2],dest=")
p.write_text(s)
