from pathlib import Path
import json,ast
here=Path(__file__).resolve().parent
names=['current','angle','cross','upper','low','front','tilt','home']
def collect():
 logs=here.parent.parent/'work'
 q={'current':[-31.947,22.06,-26.015,0,44.064,0]}
 for k in names[1:]:
  p=logs/f'empty_{k}.log'
  if p.exists() and (here/(k+'.png')).exists():
   q[k]=[x/1000 for x in ast.literal_eval(p.read_text().split('end ')[1])]
 (here/'poses.json').write_text(json.dumps(q,indent=1))
if __name__=='__main__':collect()
