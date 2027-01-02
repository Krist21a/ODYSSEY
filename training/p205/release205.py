"""P205 with capture feedback. Keep initial test untouched and use a second independent set."""
from balance205 import *
FINAL=R5/'support'
def settings():
    cfg=read(R5/'protocol.json')
    return dict(source=sha(R5/'frozen.npz'),tune=[1.35,.034],code=sha(ROOT5/'balance205.py'),
        prior=[cfg['test'][i] for i in sorted(set(range(16))|{r['seed']-2155100 for r in read(R5/'trials.json') if r['tag']=='P205' and not r['success'] and r['group']=='regular'})],
        test=[scenario(i,'regular') for i in range(2158100,2158200)],extended=cfg['extended'],
        note='Prior cases are diagnostics only. New test seeds are untouched by CEM or support selection. Gait unchanged up to 0.6 seconds past stop.')
def test5(job):
    part,c=job;dest=FINAL/f"{c['seed']}_support.npz"
    if not dest.exists():
        tmp=dest.with_suffix('.part.npz')
        r=balanced(c,dest=tmp);tmp.replace(dest)
    else:
        with np.load(dest) as a:
            assert json.loads(str(a['scenario']))==c
            r=json.loads(str(a['result']))
    if part!='test':
        prior=R5/('traces' if part=='prior' else 'extended')/f"{c['seed']}_P205.npz"
        with np.load(prior) as a,np.load(dest) as b:
            idx=len(a['time']) if r['approach_done'] is None else round((r['approach_done']+.60)/.02)
            for key in ('qpos','qvel','ctrl','com'):np.testing.assert_array_equal(a[key][:idx],b[key][:idx])
    return dict(part=part,trace=dest.name,sha=sha(dest),**r)
if __name__=='__main__':
    cfg=settings();FINAL.mkdir(exist_ok=True)
    if (FINAL/'protocol.json').exists():assert read(FINAL/'protocol.json')==cfg
    put(FINAL/'protocol.json',cfg)
    jobs=[(k,c) for k in ['prior','test','extended'] for c in cfg[k]]
    rows=[]
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(test5,jobs):
            rows.append(r)
            if len(rows)%8==0 or not r['success'] or len(rows)==len(jobs):
                print(len(rows),r['part'],r['seed'],r['success'],r['fall'],r['door_peak_N'],r['lever_peak_N'],flush=True)
                put(FINAL/'results.json',rows)
    for k in ['prior','test','extended']:
        x=[r for r in rows if r['part']==k]
        print(k,len(x),sum(r['success'] for r in x),sum(r['fall'] for r in x))
