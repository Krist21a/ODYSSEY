"""Separate additional ranging experiment. The primary controller remains unmodified."""
from select112 import *
from terrain.range_step import Ranging
from cases112 import uneven
DIR=STORE/'range'
def laser(s,path=None):
    with ground(s) as g:
        c=Ranging(new_policy('p112'),g.model,g.data)
        pipeline=CommandSource(c,s)
        r=rollout(s,Factory(pipeline),None,path)
    r.angmom=momentum_trace(r)
    if path:
        with np.load(path,allow_pickle=False) as z:data={k:z[k] for k in z.files if k!='policy'}
        np.savez_compressed(path,**data,angmom=r.angmom,policy='range')
    return r,c
def run_task(job):
    label,s,k=job
    r,c=laser(s) if k=='range' else episode(k,s)
    return dict(summarize(r),suite=label,family=k,hash=fingerprint(r),max_rad=getattr(c,'max_delta',None),
        exposed=getattr(c,'exposures',0),plans=len(c.decisions),**measure_h(r),**metrics(r))
def main(n):
    seal();DIR.mkdir(exist_ok=True,parents=True)
    jobs=[];specs=[]
    for g,c,s in load(E12/'specs.json'):
        if g in ('shards','riser'):
            specs.append((g,s));jobs.append((g,s,'range'))
    # Additional held-out tracks with the same control commands and an independent distribution of contact timing.
    for j,kind in enumerate(('shards','riser')):
        for i in range(16):
            s=uneven(8418000+100*j+i,i,kind)
            label='new_'+kind
            specs.append((label,s))
            for k in ('p111','p112','range'):jobs.append((label,s,k))
    save(DIR/'specs.json',specs)
    save(DIR/'freeze.json',dict(controller=digest(STORE/'final.npz'),sensors=digest(HERE12/'terrain/range_step.py'),specs=digest(DIR/'specs.json'),script=digest(Path(__file__))))
    with ProcessPoolExecutor(n) as pool:rows=list(pool.map(run_task,sorted(jobs,key=lambda j:j[1]['terrain'])))
    save(DIR/'raw.json',rows)
def finish():
    rows=load(DIR/'raw.json')+[r for r in load(E12/'episodes.json') if r['suite'] in ('shards','riser') and r['family']!='p110']
    assert len(rows)==144
    save(DIR/'episodes.json',rows)
    for g in ('shards','riser','new_shards','new_riser'):
        for k in ('p111','p112','range'):
            items=[r for r in rows if r['family']==k and r['suite']==g]
            print(g,k,len(items),[sum(r[f] for r in items) for f in ('alive','done','precise','plans')],Counter(r['reason'] for r in items))
if __name__=='__main__':
    if sys.argv[1]=='finish':finish()
    else:main(int(sys.argv[1]))
