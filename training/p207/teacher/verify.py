"""Audit cached geometry and independently verify all paired baseline resets."""
from build import O,T,xml,sys,mj,os,N,norm,json,hashlib,np
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def audit():
    reports=json.loads((O/'metrics.json').read_text(encoding='utf8'))
    assert digest(xml)==reports['model_sha256']
    for item in reports['raw']+[reports['holdout']]:
        assert item['sha256']==digest(T/'p18'/'rawhuman'/(item['id']+'.bvh'))
    a=dict(np.load(O/'gait.npz',allow_pickle=False))
    m=mj.MjModel.from_xml_path(os.path.relpath(xml));d=mj.MjData(m)
    names=[m.joint(i).name for i in m.actuator_trnid[:,0]]
    assert list(a['joint_names'])==names
    assert a['q'].shape==(N,29) and a['contact'].shape==(N,2)
    assert np.all((a['q']<m.jnt_range[1:,1])&(a['q']>m.jnt_range[1:,0]))
    assert np.allclose(norm(a['root'][:,3:7]),1.)
    active=a['contact'].astype(bool)
    assert np.array_equal(np.argwhere(active&~np.roll(active,1,axis=0)),[[0,0],[N//2,1]])
    assert np.all(a['clearance'][~active]>=-1.e-9)
    assert np.max(np.abs(a['clearance'][active]))<1.e-9
    ids=[np.where((m.geom_bodyid==b)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE))[0] for b in (7,13)]
    pose=np.c_[a['root'],a['q']];step=float(a['period'])/len(pose);length=float(a['period']*a['speed'])
    dp=np.zeros(m.nq);dp[0]=length
    J=np.empty((3,m.nv));slip=[];contacts=0
    for i,p in enumerate(pose):
        d.qpos[:]=p
        mj.mj_differentiatePos(m,d.qvel,2*step,pose[i-1]-(i==0)*dp,pose[(i+1)%N]+(i==N-1)*dp)
        mj.mj_forward(m,d)
        assert np.allclose(d.xpos,a['xpos'][i],atol=1e-10,rtol=0)
        assert np.allclose(d.subtree_com[1],a['com'][i],atol=1e-10,rtol=0)
        contacts+=sum(0 not in m.geom_bodyid[c.geom] for c in d.contact)
        for s in [0,1]:
            if not active[i,s]:continue
            v=[]
            for g in ids[s]:
                point=d.geom_xpos[g]-[0,0,m.geom_size[g,0]]
                if point[2]>1.e-8:continue
                mj.mj_jac(m,d,J,None,point,m.geom_bodyid[g])
                v.append(norm((J@d.qvel)[:2]))
            assert v
            slip.append(np.mean(v))
    assert not contacts
    sep=a['ankle'][:,0,0]-a['ankle'][:,1,0]
    swing=a['wrist'][:,1,0]-a['wrist'][:,0,0]
    def mean(items):
        cycles=sum([c['cycles'] for c in items],[])
        return {k:float(np.mean([e[k] for e in cycles])) for k in ['period_s','speed_mps','separation_over_leg','contralateral_r','duty']}
    return dict(sha256=digest(O/'gait.npz'),train=mean(reports['raw']),holdout=mean([reports['holdout']]),
        projected=dict(leg_m=float(a['leg_m']),speed_mps=float(a['speed']),period_s=float(a['period']),frames=N,step_m=length/2,
        touchdown_separation_m=float(np.abs(sep[::256]).mean()),separation_over_leg=float(np.abs(sep[::256]).mean()/a['leg_m']),
        duty=float(a['duty']),double_support=float(np.mean(active.all(-1))),wrist_diff_peak_to_peak_m=float(np.ptp(swing)),
        contralateral_r=float(np.corrcoef(sep,swing)[0,1]),cross_seam_max_abs_rad=float(np.max(abs(a['q'][0]-a['q'][-1]))),
        jacobian_kinematic_slip_mm_per_m=float(sum(slip)*step*1000/length),self_contacts=int(contacts)))
def baseline():
    sys.path.insert(0,str(O.parent))
    from core207 import reset,world
    m,f=world()
    cases=json.loads((O.parent/'run'/'baseline_cases.json').read_text(encoding='utf8'))
    assert len({c['seed'] for c in cases})==40
    extra=O.parent/'run'/'baseline_long.json'
    if extra.exists():
        more=json.loads(extra.read_text(encoding='utf8'))
        assert [e['seed'] for e in more]==list(range(2177100,2177104))
        cases+=more
    rows=[]
    for c in cases:
        path=O.parent/'traces'/f"{c['seed']}_P206.npz"
        with np.load(path,allow_pickle=False) as x:
            sc=json.loads(str(x['scenario']));assert all(sc[k]==v for k,v in c.items())
            d=reset(m,f,c)
            for k in ['qpos','qvel','ctrl']:
                assert np.array_equal(x[k][0],getattr(d,k)),(c['seed'],k)
            r=json.loads(str(x['result']))
            rows.append(dict(seed=c['seed'],hash=r['hash'],request=c['request'],distance=c['dist'],fall=r['fall'],success=r['success']))
    return rows
if __name__=='__main__':
    report=audit();print(report)
    rows=baseline();print('Exact reset matches',len(rows))
    (O/'verification.json').write_text(json.dumps(dict(geometry=report,paired_initial_state=rows),indent=2),encoding='utf8')
