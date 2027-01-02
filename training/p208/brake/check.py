"""Full, independently reset episodes, paired against unmodified State."""
from probe import *
import eval207
from brake208 import BrakeState

def run_one(job):
    tag,c,mode=job
    if mode: c=dict(c,brake_mode=mode)
    old=eval207.State
    m,feet=eval207.plant()
    temp=H/f'trace_{c["seed"]}_{mode}.npz'
    try:
        eval207.State=BrakeState if mode else State
        r=eval207.deterministic(c,tag,temp)
    finally:
        eval207.State=old
    with np.load(temp) as a:
        q=a['qpos'];v=a['qvel'];com=a['com'];t=a['time'];touch=a['contact'].any(2)
        k=r['approach_done']
        if k is None:
            r.update(sway=None,back=None,unload=None)
        else:
            w=(t>k-.10)&(t<k+1.05);x=q[w,0]
            post=touch[(t>=k)&(t<k+1.10)]
            unload=sum(1 for arm in post.T for idx in range(4,len(arm)-3) if arm[idx:idx+4].sum()==0 and arm[idx-4:idx].sum()==4)
            r.update(sway=np.ptp(com[w,1])*100,back=1000*np.max(np.maximum.accumulate(x)-x),unload=unload)
        r.update(mode=mode,dist=c['dist'],strict=bool(r['end_in_gate'] and r['stable']),start=hashlib.sha256(q[0].tobytes()+v[0].tobytes()).hexdigest())
    if c['seed']%20:temp.unlink()
    return r

def stats(all_rows,modes):
    result={}
    for m in modes:
        rows=[a for a in all_rows if a['mode']==m]
        if not rows:continue
        complete=[a for a in rows if a['sway'] is not None]
        result[str(m)]=dict(n=len(rows),completed=len(complete),**{k:sum(a[k] for a in rows) for k in ('success','strict','fall')},
            **{k:np.median([a[k] for a in complete]) for k in ('sway','back','cruise','duration','position_error')},unload=sum(a['unload'] for a in complete))
    return result

if __name__=='__main__':
    n=int(sys.argv[1]);modes=[0,7];tag='match0'
    jobs=[(tag,case(2183300+i,.405,(4.,8.)[i//2%2]),mode) for i in range(n) for mode in modes]
    rows=[]
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(run_one,jobs):
            rows.append(r)
            if len(rows)%20==0:print(len(rows),stats(rows,modes));put(H/'check.json',dict(summary=stats(rows,modes),rows=rows))
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['seed']==b['seed'] and a['start']==b['start']
    info=stats(rows,modes);put(H/'check.json',dict(summary=info,rows=rows))
    print(info)
