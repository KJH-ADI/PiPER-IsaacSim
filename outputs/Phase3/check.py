import math,json
for folder in ['initial','runs']:
 bad=[]
 for i,b in enumerate(json.load(open('boxes.json')),1):
  c=json.load(open(f'{folder}/{i:02}/measured.json'))
  if 'error' in c or math.dist(b['xy'],c['box'])>.003 or max(abs(x-y) for x,y in zip(b['dims'],c['edges']))>.002:bad.append((i,c.get('error',c.get('box'))))
 print(folder,bad)
