"""Recalculate PiPER report counts from the published tables using Python 3."""
import csv, statistics
from collections import Counter
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'outputs'
def table(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def total(rows,key):
    return sum(int(x[key]) for x in rows)
def check(label,value,expected):
    if value!=expected:raise ValueError(f'{label}: {value} != {expected}')
    print(label,value)
r=table('Phase1/results')
check('01 noise', [sum(x['pass']=='1' for x in r if x['method']==m and x['condition']=='noise' and x['present']=='1') for m in ('color','depth','depth_height','fusion')],[21,31,54,54])
for t in ['Phase2','Phase3']:
    r=table(t+'/results')
    check(t,(total(r,'성공'),len(r)),(27,27))
r=table('Phase3Light/results')
check('03 light',(total(r,'success'),len(r)),(25,36))
r=table('Phase4/results')
check('04 initial',(total(r,'success'),len(r)),(36,36))
for mode,n in [('PPO',246),('SAC',251),('Mix',244)]:
    r=[x for x in table('League/validation') if x['method']==mode]
    check('04 '+mode,(len(r),total(r,'success'),total(r,'stable'),total(r,'n')),(54,46,n,270))
r=table('Recovery/verified_summary')
check('05 first, retry, final, total',(*(sum(x[k]=='True' for x in r) for k in ['first','retry','success']),len(r)),(6,12,16,18))
r=table('Piper108/results')
a=table('Piper108/audit')
times=[]
for m,win,stable in [('Blend',72,389),('SoftReturn',67,374)]:
    rows=[x for x in r if x['mode']==m]
    check(m+' layout counts',Counter(int(x['n']) for x in rows),Counter({k:9 for k in range(1,10)}))
    check(m,(total(rows,'success'),total(rows,'stable'),total(rows,'lift'),sum(int(x['geometry']) for x in a if x['name'].endswith('_'+m))),(win,stable,405,405))
    times.append({x['pair']:float(x['seconds']) for x in rows if x['success']=='1'})
both=times[0].keys() & times[1].keys()
check('07 paired seconds',(len(both),*(round(statistics.mean(t[k] for k in both),2) for t in times)),(61,85.54,83.89))
for mode, final, angular in [('Blend', 395, 16), ('SoftReturn', 405, 31)]:
    audited = [x for x in a if x['name'].endswith('_' + mode)]
    check(mode + ' final, angular failures',
          (total(audited, 'final'), total(audited, 'angular')), (final, angular))
deltas = [times[0][k] - times[1][k] for k in both]
check('07 pairs faster, mean saved seconds',
      (sum(d > 0 for d in deltas), round(statistics.mean(deltas), 2)), (61, 1.65))
