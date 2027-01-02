"""Secondary guard for the measured command tape. Runs at physics rate; force is simulated."""
from precision import *
def check(locked):
    z=dict(np.load(F/'take.npz'))
    a=Sim.__new__(Sim);a.c={**scenario,'locked':locked}
    a.m,a.d,a.mon,a.feet,a.x,a.y=config(a.c)
    a.wrist=[a.m.body(k+'_wrist_yaw_link').id for k in ['left','right']]
    a.rows=[];a.sub=[];a.features=[];a.guard=False;a.save('init');a.note()
    arm=z['ctrl2'];trip=None;d=a.d;commands=[d.ctrl.copy()]
    def at(k):
        k0=int(k);return arm[k0]+(arm[k0+1]-arm[k0])*(k-k0)
    lift=np.flatnonzero(z['phase']=='lower')[0]*10
    for j in range(1,len(arm)):
        if trip is None:u=arm[j]
        else:
            elapsed=(j-trip)*.002
            # Unload by backing through up to 0.86 seconds of the arm approach.
            # Then join the unladen return targets by a bounded minimum-jerk blend.
            travel=min(.86,elapsed*1.10)
            u=at(trip-travel*500)
            blend=smooth((elapsed-.72)/.7)
            end=at(min(len(arm)-2,lift-55+max(0.,elapsed-1.30)*500))
            u=u+(end-u)*blend
        d.ctrl[:]=u;commands.append(u.copy());mj.mj_step(a.m,d);a.mon.step(d);a.note()
        if trip is None and (a.mon.fl>3.5 or a.mon.imp_l>.50):trip=j
        assert not d.warning.number.any() and not d.xfrc_applied.any() and not d.qfrc_applied.any()
        if j%10==0:
            mj.mj_fwdPosition(a.m,d);a.save('retreat' if trip else 'nominal')
    q,v=map(np.asarray,list(zip(*a.rows))[:2]);r=a.score()
    r.update(locked=locked,trip_s=trip*.002 if trip else None,gate_N=3.5,gate_Ns=.5,normal_unchanged=bool(np.array_equal(q,z['qpos']) and np.array_equal(v,z['qvel'])))
    if locked:np.savez_compressed(F/'refusal.npz',qpos=q,qvel=v,ctrl2=commands,contacts2=np.asarray(a.sub)[:,:2],device2=np.asarray(a.sub)[:,2:4],power2=np.asarray(a.sub)[:,4:],scenario=json.dumps(a.c),result=json.dumps(r))
    print(r,flush=True);return r
if __name__=='__main__':
    report=[check(False),check(True)]
    save(F/'supervision.json',report)
