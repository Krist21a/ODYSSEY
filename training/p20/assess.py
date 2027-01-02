"""Independent matched holdout trials and a continuous extended take for the short."""
from learn import *
def run(job):
    s,tag=job
    dest=RUN/'eval/traces'/f"{s['seed']}_{tag}.npz"
    family='p115' if tag!='legacy' else 'transfer'
    r=episode(s,family,SPEED,frozen() if tag=='learned' else None,dest)
    return dict(**r,policy=tag,filename=dest.name,sha256=sha(dest))
def summarize(rows):
    out={}
    for group,tag in sorted({(r['group'],r['policy']) for r in rows}):
        data=[r for r in rows if (r['group'],r['policy'])==(group,tag)]
        d=dict(n=len(data),steps=sum(r['steps'] for r in data))
        for key in ('arrival','opened','touched','power','stable','cleared','success','fall','false_on'):
            d[key]=sum(int(r[key]) for r in data)
        for k in ('duration','door_peak_N','lever_peak_N','max_depth_mm','arm_work','position_error','power_on','extra_impact_N'):
            v=[r[k] for r in data if r[k] is not None]
            d[k]=dict(median=float(np.median(v)),max=max(v)) if v else {}
        out[f'{group}_{tag}']=d
    return out
def evaluate(workers=5):
    base.verify()
    specs=read(RUN/'cases.json')
    options=[(s,tag) for tag in ('learned','base','legacy') for s in specs['test']]
    options += [(s,'learned') for name in ('negative','hard','low_g') for s in specs[name]]
    directory=RUN/'eval'
    directory.mkdir(exist_ok=True,parents=True)
    todo=[(s['seed'],tag) for s,tag in options]
    put(directory/'protocol.json',dict(trials=todo,configured_speed=SPEED,hashes=sources(),selected=sha(D/'frozen.npz'),film_rule='first successful learned regular test, extend post-release standing to 25 seconds or longer'))
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for j,r in enumerate(pool.map(run,options)):
            rows.append(r)
            if j%4==0 or not r['success']:brief(r)
            put(directory/'results.json',rows)
            if j%4==0:put(directory/'summary.json',summarize(rows))
    put(directory/'summary.json',summarize(rows))
    print([(k,v['n'],v['success'],v['power'],v['fall'],v['false_on']) for k,v in summarize(rows).items()],flush=True)
def take():
    path=RUN/'eval'
    selection=next(r for r in read(path/'results.json') if r['policy']=='learned' and r['group']=='test' and r['success'])
    old=path/'traces'/selection['filename']
    s=next(x for x in read(RUN/'cases.json')['test'] if x['seed']==selection['seed'])
    film=HERE/'film';film.mkdir(exist_ok=True,parents=True)
    dest=film/'take.npz'
    tail=1250-round(selection['end_sec']*50)-1
    assert tail>=80
    r=episode(s,'p115',SPEED,frozen(),dest,tail=tail,limit=18.)
    brief(r)
    assert r['success'] and r['steps']==1250 and r['power_on']==selection['power_on']
    with np.load(old) as a,np.load(dest) as b:
        for k in ['qpos','qvel','ctrl','device2','contacts2','power2','contact','phase','commands','com','wrists']:
            np.testing.assert_array_equal(a[k],b[k][:len(a[k])])
    put(film/'take.json',dict(selection=selection,case=s,extended=r,sim_dt_s=.002,control_dt_s=.02,source_sha256=sha(dest),controller_sha256=sha(D/'frozen.npz')))
    print('Same prefix verified',selection['steps'],r['steps'],r['power_on'],r['cycle'],flush=True)
if __name__=='__main__':
    if '--take' in sys.argv:take()
    else:evaluate(int(sys.argv[1]) if len(sys.argv)>1 else 5)
