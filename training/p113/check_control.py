"""Small deterministic tests independent of the presentation and evaluation."""
from controller113 import *
from control.mpc import solve
def qp():
    rng=np.random.default_rng(11393);maxerr=0.
    for k in range(2500):
        w=rng.uniform(.005,.28,3);a=rng.uniform(.01,.94,3)
        xi=rng.uniform(-.22,.22,2);hi=rng.uniform(.012,.13,(3,2));lo=-hi
        bias=rng.uniform(-.4,.4,(3,2))*hi
        ans=solve(a,w,xi,bias,lo,hi)
        grad=a[:,None]*(a@ans-xi)+w[:,None]*(ans-bias)
        err=np.max(np.abs(ans-np.clip(ans-grad,lo,hi)))
        assert err<1.e-10
        maxerr=max(maxerr,err)
    print('2500 paired box-QPs, projected gradient residual',maxerr)
def check_dynamics():
    w=WholeBody();m=w.m
    a=mj.MjData(m)
    rng=np.random.default_rng(11301)
    err=0.;gap=0.
    for i in range(26):
        mj.mj_resetDataKeyframe(m,a,m.key('stand').id)
        a.qpos[7:]+=rng.normal(0.,.035,29);a.qvel[:]=rng.normal(0.,.12,35)
        mj.mj_forward(m,a)
        e=SimpleNamespace(data=SimpleNamespace(qpos=a.qpos,qvel=a.qvel))
        O,com,vel=w.state(e)
        feet=a.xpos[w.feet].copy();feet[:,2]-=.037
        x=w.solve(feet,O,i%2,np.array([.019,.013]),np.array([.011,.020]),np.array([-.004,.002]),np.array([-.021,.024]),np.array([.1,-.3]),0,True)
        assert np.all(np.abs(x)<w.cap+1.e-9) and np.linalg.norm(x)>1.e-4
        M=np.zeros_like(w.M)
        mj.mj_fullM(m,M,a.qM)
        np.testing.assert_allclose(w.M,M,atol=1.e-10)
        assert np.linalg.eigvalsh(M).min()>.001
        np.testing.assert_allclose(com,a.subtree_com[1,:2],atol=1.e-10)
        mj.mj_subtreeVel(m,a)
        gap=max(gap,np.max(abs(vel-a.subtree_linvel[1,:2])))
        err=max(err,w.err)
    assert gap<1.e-9 and err<1.e-8
    print('26 independent inertia and COM checks, equilibrium and stance errors',gap,err)
def boundary():
    import copy
    from policy113 import run13
    s=chain(8671111,3)
    alt=copy.deepcopy(s);t=s['cues'][1][0];alt['cues'][1][2]=0
    args={'p':INIT}
    def pair(name):
        a,_=run13(name,s,**args);b,_=run13(name,alt,**args)
        end=t-12 if name=='p113' else t
        for k in ('q','u','ctrl'):
            np.testing.assert_array_equal(getattr(a,k)[:end+1],getattr(b,k)[:end+1])
        assert np.max(abs(a.ctrl[end+1:t+41]-b.ctrl[end+1:t+41]))>.01
    pair('p113');pair('causal')
    print('Causal command prefixes passed with and without 12 samples of preview')
if __name__=='__main__':
    qp();check_dynamics()
    if '--quick' not in sys.argv:boundary()
