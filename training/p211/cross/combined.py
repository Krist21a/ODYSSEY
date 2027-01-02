"""Separate unseen joint holdout, including failed approaches if any."""
from finalprep import *
from guard211 import run211guard
import csv
def trace(c):return FINAL5/f"{c['seed']}_{c['condition']}.npz"
def rollout(c):
    src=FINAL5/f"{c['seed']}.npz";ref=src.with_suffix('.npy')
    record=dict(seed=c['seed'],condition=c['condition'],operable=c['condition'] not in ('locked','overload'))
    if not ref.exists():
        with np.load(src) as f:r=json.loads(str(f['result']))
        return dict(record,arrival=False,fall=r['fall'],success=False,safe=False,budget=False,power=r['power'])
    dest=trace(c)
    r=run211guard(c,src,dest=dest,ref=np.load(ref))
    with np.load(dest) as z:
        assert np.isclose(z['contacts2'][:,1].max(),r['peak']) and np.isclose(z['contacts2'][:,1].sum()*.002,r['impulse'])
        assert len(z['ctrl2'])==len(z['time2']) and z['ctrl2'].shape[1]==29
        assert r['probe_angle']<.262
    return dict(record,arrival=True,sha=a5.sha(dest),action=r['action'],power=r['power'],success=r['success'],
        budget=r['safe_success'],safe=r['safe'] and r['contact'],peak=r['peak'],impulse=r['impulse'],fall=r['fall'],clear=r['clear'],
        stable=r['stable'],duration=r['duration'],tripped=r['tripped'],door=r['door'],decision=r['decision_t'],probe_angle=r['probe_angle'])
def report(rows):
    op=[r for r in rows if r['operable']];blocked=[r for r in rows if not r['operable']]
    def stat(x,k):return np.round(np.percentile([q[k] for q in x if k in q],[50,95,100]),5).tolist()
    out=dict(n=len(rows),op=len(op),success=sum(x['success'] for x in op),budget=sum(x['budget'] for x in op),
           rejected=len(blocked),safe=sum(x['safe'] for x in blocked),false_on=sum(x['power'] for x in blocked),
           falls=sum(x['fall'] for x in rows),peak_op=stat(op,'peak'),impulse_op=stat(op,'impulse'),
           peak_blocked=stat(blocked,'peak'),impulse_blocked=stat(blocked,'impulse'))
    a5.put(FINAL5/'summary.json',out);print(out)
    with open(FINAL5/'results.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
if __name__=='__main__':
    rows=[]
    assert len(a5.read(FINAL5/'source.json'))==8
    sig=[D5/'p211/guard211.py',D5/'p211/trial211.py',D5/'p205/balance205.py',D5/'p205/run/frozen.npz',*sorted((D5/'p211/run/models').glob('*.npz'))]
    a5.put(FINAL5/'frozen.json',{str(p.relative_to(D5)):a5.sha(p) for p in sig})
    with ProcessPoolExecutor(5) as pool:
        for r in pool.map(rollout,combined_cases()):
            rows.append(r)
            if len(rows)%7==0:
                print(len(rows),r['seed'],flush=True);a5.put(FINAL5/'results.json',rows)
    report(rows)
