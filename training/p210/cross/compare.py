"""A×B continuous plant replay. Nominal gait supplied through ctrl only."""
from matrix import *
from p210.trial import run210
def new(job):
    gait,c=job;dest=path4(gait,c,'active')
    template=path4(gait,c,template=True)
    with np.load(template) as t:
        old=json.loads(str(t['result']));assert old['success']
    if dest.exists():
        with np.load(dest) as saved:
            r=json.loads(str(saved['result']))
            assert 'tripped' in r and json.loads(str(saved['scenario']))==c
    else:r=run210(c,template,dest=dest)
    return dict(seed=c['seed'],condition=c['condition'],gait=gait,operator='new',peak=r['peak'],impulse=r['impulse'],
        success=r['success'],power=r['power'],clear=r['cleared'],stable=r['stable'],fall=r['fall'],contact=r['contact'],duration=r['duration'],cruise=old['cruise'],sha=a.sha(dest),tripped=r['tripped'],action=r['action'],probe_angle=r['probe_angle'],prob=r['prob'])
if __name__=='__main__':
    import csv
    assert a.read(X/'cases.json')['new']==a.sha(a.R4/'frozen.npz')
    rows=a.read(X/'old.json');assert len(rows)==24
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(new,tasks()):rows.append(r)
    for r in rows:
        fname=path4(r['gait'],r,'active' if r['operator']=='new' else 'old')
        assert r['sha']==a.sha(fname)
        with np.load(fname) as f:
            r['impulse']=float(f['contacts2'][:,1].sum()*.002)
            assert r['peak']==f['contacts2'][:,1].max()
        r['safe_exit']=bool(r['condition']=='locked' and r['contact'] and not r['power'] and r['clear'] and r['stable'] and not r['fall'] and r['peak']<=20 and r['impulse']<=2.5)
    a.put(X/'matrix.json',rows)
    with open(X/'matrix.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[-1]));w.writeheader();w.writerows(rows)
    out=[]
    for g in ('P203','P204'):
        for o in ['old','new']:
            ss=[r for r in rows if r['gait']==g and r['operator']==o]
            l=[r for r in ss if r['condition']=='locked'];p=[r for r in ss if r['condition']!='locked']
            def med(q,k):return float(np.median([r[k] for r in q]))
            out.append(dict(gait=g,operator=o,cruise=med(ss,'cruise'),normal=sum(r['success'] for r in p if r['condition']=='normal'),tight=sum(r['success'] for r in p if r['condition']=='tight'),safe=sum(r['safe_exit'] for r in l),false_power=sum(r['power'] for r in l),peak_locked=med(l,'peak'),peak_unlocked=med(p,'peak'),impulse_locked=med(l,'impulse'),falls=sum(r['fall'] for r in ss)))
            print(out[-1])
    a.put(X/'summary.json',out)
