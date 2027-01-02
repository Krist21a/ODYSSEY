"""Additional transfer probes, outside of both optimization and model selection."""
from core111 import *
from release111 import driver
from eval111 import seal

class Measurement:
    def __init__(self,name,s):
        self.compensate=name=='predict'
        self.actor=driver('p111' if self.compensate else name)()
        self.prior=None
        self.phase=self.actor.phase
        self.lag=int(s.get('delay',0))
        self.noisy=s.get('noise',0)
        self.last=None;self.rng=np.random.default_rng(s['seed']+170003)
    def act(self,e,v,w,cue):
        state=(e.data.qpos.copy(),e.data.qvel.copy())
        q,u=self.last if self.lag and self.last is not None else state
        self.last=state
        # Optional timestamp compensation. Replay only the last command, using
        # the observation one tick old. An unknown external impulse is not replayed.
        if self.compensate and self.lag and self.prior is not None:
            body=nominal();phys=body.data
            phys.qpos[:]=q;phys.qvel[:]=u;phys.qacc_warmstart.fill(0.)
            phys.ctrl[:]=np.clip(body.stand+np.clip(self.prior,-1.5,1.5),body._lo,body._hi)
            mj.mj_step(body.model,phys,nstep=10)
            q,u=phys.qpos.copy(),phys.qvel.copy()
        if self.noisy:
            q[:3]+=self.rng.normal(0.,.00015,3)
            mj.mju_quatIntegrate(q[3:7],self.rng.normal(0.,.0004,3),1.)
            q[7:]+=self.rng.normal(0.,.0004,29)
            u[:3]+=self.rng.normal(0.,.002,3)
            u[3:]+=self.rng.normal(0.,.008,32)
        q.flags.writeable=u.flags.writeable=False
        view=SimpleNamespace(data=SimpleNamespace(qpos=q,qvel=u),dt=e.dt)
        out=self.actor.act(view,v,w,cue)
        self.prior=out
        self.phase=self.actor.phase;self.timing=getattr(self.actor,'timing',(0.,0.))
        return out
def run_one(job):
    label,s,name=job
    env=environment(s['terrain']);m,d=env.model,env.data
    agents=[]
    def build(p):
        ctrl=Measurement(name,s);agents.append(ctrl)
        return ctrl
    incline=s.get('slope',0.)
    if incline:
        idx=env._floor
        quat=m.geom_quat[idx].copy();flag=int(m.geom_sameframe[idx]);reset=env.reset
        tilt=math.radians(incline)
        normal=np.array([-math.sin(tilt),0.,math.cos(tilt)])
        m.geom_quat[idx]=[math.cos(.5*tilt),0.,-math.sin(.5*tilt),0.]
        m.geom_sameframe[idx]=0
        def adjust(seed,push=False):
            state=reset(seed,push)
            np.testing.assert_allclose(d.geom_xmat[idx].reshape(3,3)[:,2],normal,atol=1e-9)
            clearance=(d.geom_xpos[env._feet]@normal-.005).min()
            d.qpos[2]+=(.00004-clearance)/normal[2]
            mj.mj_forward(m,d)
            assert abs((d.geom_xpos[env._feet]@normal-.005).min()-.00004)<1.e-6
            return state
        env.reset=adjust
    try:r=rollout(s,build)
    finally:
        if incline:
            del env.reset
            m.geom_quat[idx]=quat;m.geom_sameframe[idx]=flag
    return dict(summarize(r),family=name,suite=label,grade=incline,hash=fingerprint(r),
        triggers=len(getattr(agents[0].actor,'decisions',[])))
def main(n):
    seal()
    cases=load(DEST/'stress_specs.json')
    assert len(cases)==96
    # Isolate box terrain model caches to avoid duplicating large meshes in many workers.
    rows=[]
    for terrain in ('flat','shards'):
        jobs=[(tag,s,k) for tag,s in cases if s['terrain']==terrain for k in (('p19','p111','predict') if s.get('delay') else ('p19','p111'))]
        with ProcessPoolExecutor(n if terrain=='flat' else 3) as pool:rows.extend(pool.map(run_one,jobs))
    save(DEST/'stress.json',rows)
    for tag in dict.fromkeys(r['suite'] for r in rows):
        for name in ('p19','p111','predict'):
            rr=[r for r in rows if r['suite']==tag and r['family']==name]
            if not rr:continue
            print(tag,name,len(rr),[sum(r[k] for r in rr) for k in ('alive','done','precise','triggers')])
if __name__=='__main__':main(int(sys.argv[1]))
