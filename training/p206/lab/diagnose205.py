"""Post hoc P205 support timing. Replay only previously verified records."""
import numpy as np,sys,json,csv
from pathlib import Path
O=Path(__file__).resolve().parent;T=O.parents[1]
sys.path.insert(0,str(T))
from p203.lab.run203 import read,write,table
A=T/'p205/lab/support'
records={r['seed']:r for r in read(A/'trials.json')}
events=list(csv.DictReader((A/'landings.csv').open(encoding='utf-8-sig')))
out=[];cases=[]
for seed,r in records.items():
    if r['split']!='test':continue
    a=r['anchor_s'];stop=r['approach_done'];door=r['door_contact']
    ip=[e for e in events if int(e['seed'])==seed]
    anchor=next(e for e in ip if float(e['on_s'])==a)
    later=[e for e in ip if float(e['off_s'])>=a and float(e['on_s'])<=door]
    assert len(later)==r['readjust']
    with np.load(T/r['path']) as z:
        foot=z['feet'].mean(2)
        mid=foot[:,:,1].mean(1);com=z['com'][:,1];vy=z['qvel'][:,1]
        key=dict(seed=seed,anchor=anchor['side'],offset_ms=1000*(a-stop),reloaded=bool(later),n=len(later),dy_cm=r['dy_cm'])
        for dt in [-.64,-.44,-.24,-.12,0,.10,.18,.26,.4,.6]:
            i=round((stop+dt)*50);suffix=str(round(1000*dt))
            key['cy'+suffix]=100*(com[i]-mid[i]);key['vy'+suffix]=vy[i];key['dcm'+suffix]=100*(com[i]+.20*vy[i]-mid[i]);key['width'+suffix]=100*(foot[i,0,1]-foot[i,1,1])
        cases.append(key)
        for e in later:
            t=float(e['off_s']);i=round(t*50)
            out.append(dict(seed=seed,anchor=anchor['side'],side=e['side'],off_ms=1000*(t-stop),end_ms=1000*(float(e['on_s'])-stop),delay_ms=1000*(t-a),dx_cm=float(e['dx_cm']),dy_cm=float(e['dy_cm']),clearance_mm=float(e['clearance_mm']),unloaded_ms=float(e['unloaded_ms']),cy_cm=100*(com[i]-mid[i]),dcm_cm=100*(com[i]+.20*vy[i]-mid[i]),vy=vy[i]))
table(O/'old_unloads.csv',out);table(O/'old_cases.csv',cases)
print('anchors',[(s,sum(r['anchor']==s for r in cases)) for s in 'LR'])
for s in 'LR':
    seq=[r for r in out if r['side']==s]
    if not seq:continue
    print(s,len(seq),'before gate',sum(r['off_ms']<600 for r in seq),sum(r['end_ms']<600 for r in seq))
    print({k:np.round(np.percentile([r[k] for r in seq],[0,50,100]),3).tolist() for k in out[0] if k not in ['seed','anchor','side']})
for flag in [0,1]:
    rows=[r for r in cases if r['reloaded']==flag]
    print('reloaded',flag,len(rows))
    for d in ['cy','vy','dcm','width']:print(d,[round(float(np.median([r[k] for r in rows])),3) for k in rows[0] if k.startswith(d)])
for r in records.values():
    if not r['success']:print({k:r.get(k) for k in ['seed','net_m','approach_done','operation_start','position_cm','entry_yaw_rad','arrival','power_on','duration','stable','fall']})
