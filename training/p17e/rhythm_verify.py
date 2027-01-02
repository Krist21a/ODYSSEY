"""Frozen controller smoke tests. Never selects weights or touches the benchmark."""
from rhythm_fit import STORE,np,encode,ProcessPoolExecutor,params
from sim17e import rollout,motion
from measures import summarize
from hashlib import sha256
def run_case(s):
    out={}
    for model,p in [('mixed',params('mixed')),('rhythm',None)]:
        r=rollout(s,model,p)
        d=summarize(r)
        assert np.isfinite(r.q).all()
        out[model]=d
        if model=='mixed':qinit=r.q[0]
        else:assert np.array_equal(r.q[0],qinit)
    return out
def main():
    cases=[]
    speeds=[.17,.19,.22,.24,.26,.29,.32,.36,.39,.41]
    for i,v in enumerate(speeds):
        cases.append(motion(1196100+i,[(183,v,[0.,.24,-.24][i%3])],mu=.50+i*.025,stop=90))
    for i in range(8):
        cases.append(motion(1197200+i,[(88,.17,0.),(90,.27,.2 if i%2==0 else -.2)],
               pulses=[(90,6.5,45*i)],mu=.49+i*.03,stop=87))
    for i in range(4):
        cases.append(motion(1197300+i,[(102,.2,.23),(62,0.,0.),(108,.28,-.26)],pulses=[(253,5.,90*i)],stop=87))
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(run_case,cases))
    # Explicit and default parameters must be interchangeable.
    p=np.load(STORE/'best.npy')
    r=rollout(cases[0],'rhythm')
    explicit=rollout(cases[0],'rhythm',p)
    for k in ('q','u','ctrl','t','low','ct'):
        assert np.array_equal(getattr(r,k),getattr(explicit,k)),k
    summary={}
    for label,idx in [('clean',slice(0,10)),('push',slice(10,18)),('brake',slice(18,22))]:
        summary[label]={}
        for key in ('mixed','rhythm'):
            rec=[a[key] for a in results[idx]]
            m={k:sum(r[k] for r in rec) for k in ('alive','done','precise','n')}
            m['episodes']=len(rec)
            for k in ('cadence','error_cm','yaw_deg','support_knee_deg','leg_accel_rms','arm_span_deg','elbow_span_deg','settle_s'):
                a=[r[k] for r in rec if r[k] is not None]
                m[k]=float(np.median(a)) if a else None
            summary[label][key]=m
            print(label,key,{k:round(v,2) if v is not None else None for k,v in m.items()},flush=True)
    with np.load(STORE/'pilot.npz') as z,np.load(STORE/'grid.npz') as g:
        counts=dict(pilot_steps=int(z['results'][:,:,1].sum()),turn_grid_steps=int(g['results'][:,:,0].sum()))
    print(counts)
    doc=dict(hash=sha256((STORE/'best.npy').read_bytes()).hexdigest(),default_same_as_explicit=True,
             summary=summary,records=results,scenarios=cases,screen_counts=counts)
    (STORE/'check.json').write_text(encode(doc),encoding='utf8')
if __name__=='__main__':main()
