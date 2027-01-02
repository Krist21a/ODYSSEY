"""Select informative episodes from locked records and resimulate for the film.
These are outcome-stratified examples, never used for aggregate scores.
"""
from common110 import *
from diagnostics import no_push
from concurrent.futures import ProcessPoolExecutor
from assess110 import checkseal
def record(job):
    s,k,expected,control=job
    name=str(s['seed'])+'_'+k+('_control' if control else '')+'.npz'
    dest=TEST/'traces'/name
    r=run(k,no_push(s) if control else s,dest)
    assert fingerprint(r)==expected,name
    with np.load(dest,allow_pickle=False) as z:
        for f in z.files:
            if z[f].dtype.kind=='f':assert np.isfinite(z[f]).all()
        assert str(z['policy'])==k and np.array_equal(z['contact'],r.ct)
        assert np.array_equal(z['time'],DT*np.arange(r.n+1))
        assert not control or not np.any(z['push'])
    return dict(path=name,seed=s['seed'],family=k,frames=r.n+1,twin=control,hash=expected,sha256=digest(dest))
def choose(data):
    specs={s['seed']:s for g,c,s in load(TEST/'specs.json')}
    rows={(e['seed'],e['family']):e for e in data}
    def entry(r,k='p19'):return rows[r['seed'],k]
    ours=[e for e in data if e['family']=='p110']
    chosen={}
    def pick(key,group,condition,rank):
        possible=[r for r in ours if r['suite']==group and condition(r) and r['seed'] not in chosen.values()]
        if possible:chosen[key]=min(possible,key=rank)['seed']
    pick('walk','straight',lambda r:r['precise'] and r['speed_target']>.254,lambda r:abs(r['advance_cm']-13.))
    pick('continuous','chain',lambda r:r['precise'],lambda r:abs(r['switch_jerk']-455))
    chosen['old']=2884501
    def strong(r):return r['precise'] and r['step_resumed'] and r['post_cue_pass'] and r['step_delay_s']<.8
    def priority(r):return (entry(r)['alive'],entry(r,'p18')['precise'],abs(r['step_delay_s']-.38),r['seed'])
    pick('same_hand','new',lambda r:strong(r) and r['same_cue_resumed'] and r['step_world_cm']>4.,priority)
    pick('switch','new',lambda r:strong(r) and r['category'] in ('change','turn_gesture'),priority)
    pick('steering','new',lambda r:strong(r) and r['step_world_cm']>=5. and not entry(r)['alive'],
        lambda r:(entry(r,'p18')['alive'],abs(r['step_world_cm']-9.),r['seed']))
    pick('both','new',lambda r:strong(r) and entry(r)['alive'] and entry(r,'p18')['alive'],
        lambda r:abs(r['step_world_cm']-6.))
    pick('braking','new',lambda r:r['precise'] and r['step_recovered'] and r['category']=='brake',priority)
    pick('failure','new',lambda r:not r['alive'],lambda r:(-entry(r)['precise']-entry(r,'p18')['precise'],r['seed']))
    pick('regression','challenge',lambda r:r['precise'] and not entry(r)['alive'] and r['step_recovered'],lambda r:r['seed'])
    # Keep early examples chosen for the storyboard even if a later example
    # ranks ahead of them on the full evaluation.
    for seed in (5812209,5812216,5812204,5812202):
        if seed not in chosen.values():chosen['example_'+str(seed)]=seed
    for key,seed in chosen.items():
        r=rows[seed,'p110'];s=specs[seed]
        print(key,seed,[rows[seed,k]['reason'] for k in FAMILIES],s['pulses'],s.get('cues',''),
            [r.get(k) for k in ['step_foot','step_world_cm','step_delay_s','recovery_s','resumed','same_cue_resumed']],flush=True)
    return chosen,specs,rows
if __name__=='__main__':
    checkseal()
    if '--partial' in sys.argv:
        data=[json.loads(x) for x in (TEST/'progress.jsonl').read_text(encoding='utf8').splitlines()]
    else:data=load(TEST/'episodes.json')
    chosen,specs,rows=choose(data)
    if '--run' in sys.argv:
        assert len(data)==603
        (TEST/'traces').mkdir(parents=True,exist_ok=True)
        save(TEST/'selected.json',chosen)
        jobs=[(specs[u],k,rows[u,k]['hash'],False) for u in chosen.values() for k in FAMILIES]
        jobs+=[(specs[u],'p110',rows[u,'p110']['twin_hash'],True) for u in chosen.values() if specs[u]['pulses']]
        with ProcessPoolExecutor(5) as pool:proof=list(pool.map(record,jobs))
        save(TEST/'reproduction.json',proof)
        print('Verified',len(proof),'trajectories')
