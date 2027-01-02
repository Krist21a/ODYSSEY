"""Verify announcement causality, unannounced interruptions and the smoothing objective."""
from probe import *
from release112 import schedule
from blend13.flow import install,DEFAULT,coefficients,HORIZON,SIZE

def trial(case,preview):
    c=install(Controller())
    c.preview_ok=preview
    r=rollout(case,Factory(CommandSource(c,case)))
    assert np.isfinite(r.ctrl).all()
    return r,c

def check():
    # D2 and D3 are zero for affine sequences, the history is a hard boundary.
    a,b=DEFAULT[2:4];K=coefficients(a,b)
    t=np.arange(SIZE,dtype=float)
    np.testing.assert_allclose(K@np.r_[t,-3.,-2.,-1.],t,atol=1.e-8)
    rng=np.random.default_rng(8668001)
    w=rng.standard_normal((SIZE+3,18))
    plan=K@w
    stacked=np.vstack((w[-3:],plan))
    # Gradient vanishes in the unconstrained future samples.
    I=np.eye(SIZE+3)
    A=np.diff(I,n=2,axis=0)[1:];B=np.diff(I,n=3,axis=0)
    g=plan-w[:SIZE]+(a*(A.T@(A@stacked))+b*(B.T@(B@stacked)))[3:]
    assert np.abs(g).max()<1.e-8
    s=motion(8668010,[(67,.194,0.)],mu=.536,start=25,stop=22)
    dummy=Controller()
    base=rollout(s,Factory(CommandSource(dummy,s)))
    none,_=trial(s,False)
    assert fingerprint(none)==fingerprint(base)
    t0=37
    results=[];response=[]
    for cue in range(1,8):
        case=dict(s,cues=[[t0,88,cue]])
        r,c=trial(case,True)
        m,d=trial(case,False)
        old=Controller()
        old.preview_ok=False
        before=rollout(case,Factory(CommandSource(old,case)))
        def latency(z):
            delta=np.degrees(np.max(np.abs(z.q[t0:t0+31,22:]-base.q[t0:t0+31,22:]),axis=1))
            return [int(20*np.flatnonzero(delta>cut)[0]) for cut in (.05,.5,2.)]
        response.append([cue,latency(before),latency(m)])
        assert c.actor.events==2 and c.actor.starts==2
        assert d.actor.events==2 and d.actor.starts==0
        for field in ('q','u','ctrl'):
            x=getattr(base,field)
            np.testing.assert_array_equal(getattr(r,field)[:t0-HORIZON+1],x[:t0-HORIZON+1])
            np.testing.assert_array_equal(getattr(m,field)[:t0+1],x[:t0+1])
        delta=np.degrees(np.max(np.abs(r.q[:t0+1,22:]-m.q[:t0+1,22:]),axis=1))
        ix=np.flatnonzero(delta>.05)
        results.append([cue,round(float(delta[-1]),4),int((t0-ix[0])*20) if len(ix) else None])
    actor=install(Controller()).actor
    minima=[]
    for cue in range(1,8):
        d=actor.source.prims[cue,10,3:]
        actor.prepare(cue,0)
        assert (actor.program[:12,3:17]@d>0.).all()
        actor.prepare(cue,12)
        minima.append(round(float((actor.program[:12,3:17]@d).min()/(d@d)*100.),3))
    print('first 12 planned offsets / minimum projected percentage of primitive at frame 10',minima)
    print('manual cue / P112, P113 latency ms for [.05,.5,2] deg',response)
    print('cue, max joint difference [deg], first lead >0.05 deg [ms]',results)
    case=dict(s,cues=[[28,40,5],[40,53,6],[53,62,2],[62,68,4],[68,91,7]])
    m,c=trial(case,False)
    assert c.actor.events==6 and not c.actor.starts and not m.fall
    print('PASS fixed history, least squares, gait identity, causal prefixes and rapid key changes')
if __name__=='__main__':check()
