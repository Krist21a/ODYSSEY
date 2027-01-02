"""P208. Trace integrity, 500 Hz feet and body measurements, independent of the actor."""
from pathlib import Path
import os,sys,time,json,argparse
from concurrent.futures import ProcessPoolExecutor
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
O=Path(__file__).resolve().parent; T=O.parents[1]
sys.path.insert(0,str(T))
from p207.audit.replay import replay,read,save,measures,digest,median,np,provenance
from p207.audit.actor import audit
from functools import lru_cache
STATS=O/'records'
SOURCE={**provenance(),'new_audit':digest(Path(__file__)),'actor':digest(T/'p207/audit/actor.py')}
def src(seed,tag):
    return (O.parent if tag not in ['P206','P207','Mild'] else O)/'traces'/f'{seed}_{tag}.npz'
@lru_cache(None)
def limits():
    from p116.cabinet import build
    return build(x=500.285,y=-.12).actuator_ctrlrange.copy()
def extras(b,r,a):
    t=b['time'];q=b['qpos'];c=b['case'];s=a['steps'];load=a['grf']/b['weight']
    stop=r['stop_s'];cruise=(t>1)&(t<(stop if stop is not None else t[-1])-.75)
    hits=[(round(50*x),int(j)) for x,dx,j in s if 1.<x<(stop if stop is not None else t[-1])-.75]
    duration=np.diff([k for k,j in hits])*.02
    good=len(duration)>=2 and np.mean(duration)>0
    # Exclude any torso-ground impacts from the foot force channels; the sole meter reads foot spheres only.
    delays=[];missed=0
    for k,j in hits:
        f=load[k:k+21]
        majority=(f[:,j]>=f[:,1-j])&(f[:,j]>=.25)
        ids=np.flatnonzero(majority[1:]&majority[:-1])
        if ids.size:delays.append(int(ids[0])*20)
        else:missed+=1
    support=load[cruise]>=.07
    single=support.sum(1)==1
    total=(load[cruise].sum(1)>.2)
    def ratio(l,r):
        return 100*abs(l-r)/max(1,l+r)
    single_left=single&support[:,0]; single_right=single&support[:,1]
    single_share=float(single.mean()) if len(single) else None
    asym=ratio(single_left.sum(),single_right.sum()) if single.any() else None
    foot=b['feet'].mean(2)
    dy=b['com'][cruise,1]-foot[cruise,:,1].mean(1)
    pivot=np.where(single_left,1,-1)
    proxy=median(dy[single]*pivot[single]*100) if single.any() else None
    # Absolute 60/20 cm landmarks supplement each controller's own stopping timestamp.
    def crossing(d):
        idx=np.flatnonzero(q[:,0]>=c['dist']-d)
        return int(idx[0]) if len(idx) else None
    def velocity(d):
        i=crossing(d)
        return float((q[i,0]-q[i-10,0])/.2) if i is not None and i>=10 else None
    end=crossing(.20)
    sway=np.ptp(b['com'][end:,1])*100 if end is not None else None
    late=[(float(x),float(delta),int(j)) for x,delta,j in s if stop is not None and stop-1.50<x<stop+1.]
    # Late unloading is a diagnostic, not an error label. Any new drop below 7% BW for >=80 ms.
    unload=[0,0]
    if stop is not None:
        for j in range(2):
            low=load[:,j]<.07
            ids=np.flatnonzero((~low[:-1])&low[1:])+1
            unload[j]=sum(bool(t[k]>=stop and t[k]<stop+1.05 and k+3<len(t) and low[k:k+4].all()) for k in ids)
    else:unload=[None,None]
    late_hits=[z for z in late if z[0]>=stop]
    return dict(cross=bool(q[:,0].max()>=c['dist']-.05),max_x_m=q[:,0].max(),mean_step_cm=100*r['cruise_mps']*np.mean(duration) if good else None,
        interval_cv_pct=100*np.std(duration)/np.mean(duration) if good else None,
        single_fraction=single_share,single_asym_pct=asym,support_com_cm=proxy,transfer_ms=median(delays),transfer_misses=missed,
        speed_at_60cm=velocity(.60),speed_at_20cm=velocity(.20),last20cm_sway_cm=sway,
        late_unload_L=unload[0],late_unload_R=unload[1],any_unload=bool(sum(unload)>0) if stop is not None else None,
        post_lock_hits=len(late_hits) if stop is not None else None,tiny_late_hits=sum(abs(z[1])<9 for z in late) if stop is not None else None,
        last_steps=late[-3:])
def process(path):
    stem=STATS/path.stem
    sha=digest(path)
    rowfile=stem.with_suffix('.json')
    auxfile=stem.with_suffix('.npz')
    if rowfile.is_file() and auxfile.is_file():
        old=json.loads(rowfile.read_text(encoding='utf8'))
        if old['software']==SOURCE and old['row']['sha256']==sha and old['row']['aux_sha']==digest(auxfile):
            return old['row']
    seed,tag=path.stem.split('_',1)
    z=read(path)
    b=replay(z,independent=tag!='P206')
    r,aux=measures(b);c=b['case']
    assert c['seed']==int(seed) and c['flat'] and c['g']==9.81
    if 2188000<=int(seed)<2188020:
        expected=json.loads((O/'grid.json').read_text(encoding='utf8'))[int(seed)-2188000]
        assert all(c[k]==v for k,v in expected.items())
    assert r['reported_fall']==r['fall_any']
    actor=audit(path,limits()) if tag in ('P207','Mild') else None
    r.update(extras(b,r,aux))
    np.savez_compressed(auxfile,grf=aux['grf'],steps=aux['steps'],weight=b['weight'])
    r.update(path=path.relative_to(T).as_posix(),sha256=sha,aux_sha=digest(auxfile),tag=tag,
        condition=json.dumps({k:c[k] for k in ('seed','dist','mu','side','flat','right','request','g')},sort_keys=True))
    save(rowfile,dict(row=r,software=SOURCE,actor=actor))
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+')
    p.add_argument('--start',type=int,default=2188000)
    p.add_argument('--count',type=int,default=20)
    p.add_argument('--jobs',type=int,choices=[1,2,3],default=3)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    STATS.mkdir(exist_ok=True,parents=True)
    paths=[src(i,tag) for tag in args.tags for i in range(args.start,args.start+args.count)]
    if args.partial:paths=[p for p in paths if p.exists()]
    assert paths and all(p.exists() for p in paths)
    start=time.perf_counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        for j,r in enumerate(pool.map(process,paths),1):
            if j==1 or j%5==0 or j==len(paths):
                print(j,len(paths),r['path'],round(time.perf_counter()-start,2),flush=True)
