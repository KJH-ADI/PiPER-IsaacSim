from pathlib import Path
import json
from datetime import datetime
print(datetime.now().strftime('%H:%M:%S'))
for key in ['T','E']:
 rows=[]
 for file in sorted(Path().glob(key+'??.json')):rows.extend(json.loads(file.read_text()))
 print(key,len(rows),[(k,len(sub),sum(a['stable'] if key=='T' else a['success'] for a in sub),sum(a['stable'] for a in sub),sum(bool(a['error']) for a in sub)) for k in ['PPO','SAC','Mix'] if (sub:=[r for r in rows if r['method']==k])])
print(json.load(open('status.json'))['msg'])
