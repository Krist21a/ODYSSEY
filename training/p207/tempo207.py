"""Post-freeze timing intervention. Blend learned phase increment toward a slower reference only in steady travel."""
from eval207 import *
def build_models():
    w=load('frozen');b=Brain(w);obs=[];target=[]
    # Projection onto the existing neural features from development sensor states only.
    for i in range(2170000,2170024):
        a=dict(np.load(D/'rolls'/f'{i}.npz'));s=State(json.loads(str(a['scenario'])))
        for j in range(0,len(a['planner']),2):
            t=j*.02;p=a['planner'][j,2]*np.pi
            x=s.sense(a['qpos'][j],a['qvel'][j],a['ctrl'][j],j,p)
            f=b.features(x);gate=smooth((t-1.06)/1.1)*smooth((s.c['dist']-a['qpos'][j,0]-.19)/.65)
            obs.append(f);target.append(gate)
    F=np.stack(obs);m=F.T@F+.3*np.eye(F.shape[1]);k=np.linalg.solve(m,F.T@np.asarray(target))
    for j,lag in enumerate([0.,.008,.014,.019,.024,.029,.034,.039]):
        np.savez(R/f'tempo{j}.npz',**{**w,'rate':w['rate']-lag*k})
def score(arg):
    c,tag,path=arg;r=deterministic(c,tag,path)
    a=np.load(path);down=a['contact'].any(2);foot=a['feet'].mean(2);u=a['time'];stop=r['approach_done'] or u[-1];idx=[(i,j) for i in range(75,len(u)) for j in range(2) if u[i]<stop-.92 and down[i,j] and not down[i-5:i,j].any()]
    sep=[foot[i,j,0]-foot[i,1-j,0] for i,j in idx]
    r.update(gap=100*np.median(sep) if sep else None,cadence=3000/np.median(np.diff([i for i,j in idx])) if len(idx)>1 else None)
    return r
def go(tag,cases,ex,dir):
    return list(ex.map(score,[(c,tag,R/dir/f"{c['seed']}_{tag}.npz") for c in cases]))
if __name__=='__main__':
    build_models();rows=[]
    with ProcessPoolExecutor(7) as ex:
        for j in range(8):
            x=go(f'tempo{j}',[case(i,.405,5.) for i in range(2172600,2172608)],ex,'tempodev')
            sr=dict(index=j,success=sum(a['success'] for a in x),fall=sum(a['fall'] for a in x),strict=sum(a['end_in_gate'] and a['stable'] for a in x),**{k:np.median([a[k] for a in x if a[k] is not None]) for k in ('gap','cadence','cruise')})
            print(sr,flush=True);rows.append(dict(**sr,records=x));put(R/'tempo_dev.json',rows)
        def key(r):return r['success']-1.5*r['fall']+.2*r['strict']+.51*r['gap']-.06*r['cadence']-55*abs(r['cruise']-.405)
        win=max(rows[1:],key=key);tag='tempo'+str(win['index'])
        put(R/'tempo_choice.json',dict(tag=tag,score=key(win)))
        cs=[case(i,.405,4. if i<2178540 else 8.) for i in range(2178520,2178560)]
        for k in ['tempo0',tag]:
            x=go(k,cs,ex,'tempotest');put(R/f'paired_{k}.json',x)
            print(k,sum(a['success'] for a in x),sum(a['fall'] for a in x),[np.median([a[t] for a in x if a[t]]) for t in ('gap','cadence','cruise')])
