"""Frozen guard evaluated on new devices. Same gait and starting pose. Additional audit per new take."""
from guard214 import *
import audit214 as audit,tempfile,contextlib,io
GUARD=opts[4]
def paired(arg):
    i,c=arg
    b,_=simulate(c,None,True);a,law=simulate(c,GUARD,True)
    ra,rb=check(a),check(b)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        p=Path(tmp)/'episode.npz';a.store(p)
        audit.OUT=Path(tmp)
        with contextlib.redirect_stdout(io.StringIO()):r=audit.audit(p,'a')
        short={k:r[k] for k in ('verified_thumb_pinch','verified_pinch','powered_stable','inside_load_budget','total_opposed_s','opposed_advance_rad','qpos_max_error','qvel_max_error','stable','clear','fall')}
        if i in [0,16] or not ra['task'] or not r['verified_thumb_pinch']:
            fn=RUN/('held_%02d.npz'%i)
            fn.write_bytes(p.read_bytes())
    return dict(index=i,case=c,trigger=law.trigger,before=rb,after=ra,audit=short)
if __name__=='__main__':
    a,l=simulate(SCENE,GUARD,True)
    assert l.trigger is None and np.array_equal(np.stack([r[0] for r in a.samples]),np.load(RUN/'take.npz')['ctrl2'])
    rng=np.random.default_rng(27142);cases=[]
    for rad,dv in ((.002,.05),(.008,.20)):
        for i in range(16):
            dx,dy,dam,fr=rng.uniform(-1,1,4)
            cases.append(dict(SCENE,dist=SCENE['dist']+dx*rad,side=SCENE['side']+dy*rad,damping=SCENE['damping']*(1+dam*dv),friction=SCENE['friction']*(1+fr*dv)))
    (RUN/'holdout_config.json').write_text(json.dumps(dict(seed=27142,guard=GUARD,nominal_replay_exact=True,scenarios=cases),indent=1))
    with ProcessPoolExecutor(6) as pool:
        results=[]
        for row in pool.map(paired,enumerate(cases)):
            results.append(row)
            (RUN/'holdout.json').write_text(json.dumps(results,indent=1,default=lambda x:x.item()))
            if len(results)%8==0:
                rows=results[-8:]
                print(len(results),[sum(q[k]['task'] for q in rows) for k in ('before','after')],sum(q['audit']['verified_thumb_pinch'] for q in rows),flush=True)
