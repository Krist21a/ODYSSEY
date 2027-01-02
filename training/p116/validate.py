"""Build the fixed-case P1.16 audit, or repeat it without changing any file with --check."""
from bench import *
import math
from g1_env import G1Env
from p116.cabinet import ASSET,HOLD,MIN_FORCE,MIN_IMPULSE

CASES=[
    ('work',{}), ('none',{}), ('miss',{}), ('abort',{}), ('weak',{}), ('lever_only',{}),
    ('locked',{'locked':True}), ('far',{'x':.55}), ('drag',{'resistance':120.}),
    ('shifted',{'x':.292,'y':-.094,'resistance':1.45}), ('lowg',{'gravity':4.}),
    ('overtravel',{})
]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def verify_model():
    original=G1Env().model;m=build()
    assert m.nu==original.nu==29 and m.nv==37 and m.nq==38
    for field in ('body_mass','body_inertia','body_ipos','body_iquat','dof_armature','dof_damping','dof_frictionloss','jnt_axis','actuator_ctrlrange','actuator_gainprm','actuator_trnid'):
        before=getattr(original,field);after=getattr(m,field)
        np.testing.assert_array_equal(after[:len(before)],before)
    assert not m.neq and not m.ntendon and m.jnt_type[0]==mj.mjtJoint.mjJNT_FREE
    assert m.opt.timestep==.002 and m.opt.gravity[2]==-9.81
    m2=build(x=2.285,y=.03,resistance=1.23,gravity=4.)
    d2=mj.MjData(m2);mj.mj_resetDataKeyframe(m2,d2,m2.key('stand').id);mj.mj_forward(m2,d2)
    np.testing.assert_allclose(d2.geom('cab_door_pad').xpos,[2.289,0.,1.072],atol=1.e-8)
    d=mj.MjData(m);mj.mj_resetDataKeyframe(m,d,m.key('stand').id);mj.mj_forward(m,d)
    np.testing.assert_allclose(d.geom('cab_door_pad').xpos,[.289,-.15,1.072],atol=1.e-8)
    np.testing.assert_allclose(d.geom('cab_lever_pad').xpos,[.384,-.12,.955],atol=1.e-8)
    assert not np.any(m.actuator_trnid[:,0]>=30)
    mon=Monitor(m);mj.mj_step(m,d)
    q,v=d.qpos.copy(),d.qvel.copy()
    mon.step(d)
    np.testing.assert_array_equal(d.qpos,q);np.testing.assert_array_equal(d.qvel,v)
    try:mon.step(d)
    except ValueError:pass
    else:raise RuntimeError('Repeated times must not add to hold duration')
    # Conservative analytic separation of two closest swept features. No state is changed.
    # Vectors measured in XZ relative to the hinge centers. Lever rotates toward +X,
    # so its smallest possible X is at zero angle. Its height is bounded by its radius.
    L=m.geom('cab_lip');P=m.geom('cab_lever_pad')
    R=np.linalg.norm((abs(L.pos)+L.size)[[0,2]])
    V=np.linalg.norm((abs(P.pos)+P.size)[[0,2]])
    piv=m.body('lever').pos-m.body('door').pos
    gap=np.hypot(piv[0]+P.pos[0]-P.size[0],-piv[2]-V)-R
    overlap=(m.body('lever').pos[2]+P.pos[2]+P.size[2])-(m.body('door').pos[2]+L.pos[2]-L.size[2])
    assert gap>.003 and overlap>.011
    return dict(xml_sha256=sha(ASSET/'g1.xml'),free_base=True,actuators=m.nu,nq=m.nq,nv=m.nv,
        passive_hinges=2,hand_collision='original visual mesh convex hull, unchanged body mass and inertia',
        interlock='partial cover and ordered electrical latch',physical_overlap_mm=float(1000*overlap),
        conservative_pad_to_lip_gap_mm=float(1000*gap),door_threshold_rad=DOOR_OPEN,
        lever_threshold_rad=LEVER_ON,hold_steps=HOLD,force_N=MIN_FORCE,impulse_Ns=MIN_IMPULSE)
def main():
    report=dict(model=verify_model(),versions=dict(numpy=np.__version__,mujoco=mj.__version__),tests={})
    out=HERE/'results';check='--check' in sys.argv
    files=[HERE/x for x in ('cabinet.py','bench.py','validate.py')]+[HERE.parent/'p20/arm/kinematic.py']
    report['sources']={str(p.relative_to(HERE.parent).as_posix()):sha(p) for p in files}
    if check:
        original=json.loads((out/'report.json').read_text('utf8'))
        for k in ('model','sources','versions'):assert report[k]==original[k],k
    else:out.mkdir(exist_ok=True)
    tests=report['tests']
    for name,kw in CASES:
        path=out/(name+'.npz')
        row=run(name,save=None if check else path,**kw)
        tests[name]=row
        with np.load(path,allow_pickle=False) as z:
            l=z['loads']
            assert len(l)==10*len(z['state'])
            np.testing.assert_allclose(l[:,0],np.arange(1,len(l)+1)*STEP,atol=1.e-9)
            np.testing.assert_array_equal(l[9::10,1:3],z['state'][:,36:38])
            assert row['hash']==hashlib.sha256(z['state'].tobytes()+z['control'].tobytes()+l.tobytes()).hexdigest()
            if row['power']:
                idx=np.flatnonzero(l[:,5])[0]
                assert np.all(l[idx-HOLD+1:idx+1,2]>=LEVER_ON)
                assert np.all(l[idx-HOLD+1:idx+1,1]>=DOOR_OPEN)
                assert l[idx:,5].all() and row['t_on']==l[idx,0]
                assert [e['kind'] for e in row['events']]==['door_contact','door_open','lever_contact','power_on']
        row['file_sha256']=sha(path)
        if check:
            assert row['hash']==original['tests'][name]['hash'],name
            assert row['file_sha256']==original['tests'][name]['file_sha256'],name
        print(name,'angles',round(row['door_max'],4),round(row['lever_max'],4),'N',round(row['peak_d'],2),
              round(row['peak_l'],2),'power',row['power'],'stable',row['stable'],'complete',row['success'],flush=True)
    for name in ('work','shifted','lowg'):
        assert tests[name]['success'] and tests[name]['depth_mm']<2.
    for name in ('none','miss','abort','weak','lever_only','locked','far','drag'):
        assert not tests[name]['power'] and not tests[name]['success']
    for name in ('none','miss','far'):assert tests[name]['peak_l']==tests[name]['peak_d']==0.
    assert tests['abort']['door_max']>DOOR_OPEN and tests['abort']['peak_l']==0.
    assert tests['weak']['peak_l']>0 and tests['weak']['lever_max']<LEVER_ON
    assert tests['lever_only']['peak_d']==0 and tests['lever_only']['lever_end']>LEVER_ON
    assert tests['overtravel']['power'] and not tests['overtravel']['alive'] and not tests['overtravel']['success']
    if not check:(out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print('Verified',len(tests),'fixed bench cases. Four contacts/thresholds and continuous latch checked.')
if __name__=='__main__':main()
