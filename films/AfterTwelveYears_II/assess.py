"""Headless paired validation. Never use a recorded state to drive the physical bodies."""
from precision import *
from pathlib import Path
def compare(one):
    v=one['qvel'];u=one['ctrl'];w=one['wrists'];q=one['qpos']
    stats=jerkmetric(q,v,u,w)
    ct=one['contacts2'];on=one['power2'][:,1];timestamps=one['time2']
    stats.update(door_N=ct[:,0].max(),lever_N=ct[:,1].max(),impulse_Ns=ct[:,1].sum()*.002,
        door_impulse_Ns=ct[:,0].sum()*.002,lever_above_01N_s=(ct[:,1]>.10).sum()*.002,
        power_film_s=timestamps[np.argmax(on)]-1.88,safe_success=json.loads(str(one['result']))['safe_success'])
    return stats
if __name__=='__main__':
    import precision
    snap=F/'check_take';snap.mkdir(exist_ok=True)
    profile=read(F/'profile.json')
    import shutil
    shutil.copyfile(F/'reference213.npz',snap/'reference213.npz')
    precision.F=snap
    test=run(profile,True)
    new=dict(np.load(F/'take.npz'))
    with np.load(snap/'take.npz') as again:
        keys=['ctrl2','qpos','qvel','contacts2','device2','power2','governor']
        constant={k:np.array_equal(again[k],new[k]) for k in keys}
        assert all(constant.values())
    precision.F=F
    keys=['qpos','qvel','ctrl','com']
    for k in keys:np.testing.assert_array_equal(new[k][:H+1],z[k][:H+1])
    for k in ['ctrl2','contacts2','power2','device2']:np.testing.assert_array_equal(new[k][:10*H+1],z[k][:10*H+1])
    timeline=read(F/'plan.json')
    assert timeline['source']==sha(F/'take.npz') and timeline['metrics']['qv_max']==[0.,0.]
    assert read(F/'raw.json')['plan']==sha(F/'plan.json')
    assert read(F/'selected.json')['take']==sha(F/'take.npz')
    assert read(F/'blend_check.json')['sha256']==sha(F/'AfterTwelveYears.blend')
    assert all(k.startswith(('right_rubber_hand / Traction strip','right_rubber_hand / Ribbed elastomer')) for k in read(F/'fit.json')['overlaps'])
    assert np.array_equal(new['power2'][:,1].astype(bool),np.arange(len(new['power2']))>=11595)
    print('Fresh replay',constant)
    # Negative control. Apply the same actuator signals to the locked rig.
    m,d,mon,feet,x,y=config({**scenario,'locked':True})
    for j,t in enumerate(new['ctrl2'][1:]):
        d.ctrl[:]=t;mj.mj_step(m,d);mon.step(d)
        if mon.peak_l>20 or mon.imp_l>2.5 or d.qpos[2]<.56:break
    assert not mon.power
    locked=dict(power=bool(mon.power),ticks=j+1,door=bool(mon.opened),lever_contact=bool(mon.touched_l),peak_N=mon.peak_l,impulse_Ns=mon.imp_l,stopped_before_end=bool(j+2<len(new['ctrl2'])))
    print('Locked control (same commands)',locked)
    zero=run(profile[:-2]+[0,0])
    out=dict(original=compare(z),refined=compare(new),identical_from_reset_ticks=804,repeated=constant,locked=locked,
        reference_without_probe_hold=zero,total_tuning_cases=34,tuning_successes=sum(r['safe_success'] for file in ['sweep.json','refine.json'] for r in read(F/file)))
    save(F/'assessment.json',out)
    print(out['original'],out['refined'],out['tuning_successes'])
