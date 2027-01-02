"""Read-only release checks for training, scores, motion evidence and playback."""
from freeze113 import *
from live113 import resolve
from check_control import qp,check_dynamics
def sha(rows):return hashlib.sha256(b''.join(x.tobytes() for x in rows)).hexdigest()
def qa():
    lock=verify()
    ref=load(T13/'reference.json')
    assert ref['sha']==digest(T13/'reference.npz') and ref['n']==56 and ref['total']==21630
    for name,n,s,v in [('mpc',12,146547,44476),('rapid',8,57894,23631)]:
        folder=T13/name
        for k,h in load(folder/'config.json')['hashes'].items():assert digest(ROOT/k)==h,k
        with np.load(folder/'state.npz') as z:
            assert [int(z[k]) for k in ('iteration','steps','valid_steps')]==[n,s,v]
            assert np.linalg.norm(z['best']-z['origin'])>.01 and np.linalg.eigvalsh(z['C']).min()>0
            np.testing.assert_array_equal(z['best'],np.load(folder/'best.npy'))
            rng=np.random.default_rng();rng.bit_generator.state=json.loads(str(z['rng']))
    assert lock['selected']==max(lock['dev'],key=lambda k:lock['dev'][k]['score'])
    np.testing.assert_array_equal(gains(),candidates()[lock['selected']])
    for k,h in load(T13/'rapid/locked.json')['hashes'].items():assert digest(ROOT/k)==h
    rows=load(E13/'episodes.json');variants=load(E13/'variants.json')
    index={(r['seed'],r['family']):r for r in rows+variants}
    assert len(index)==552+316 and len(rows)==552
    assert all(r['scenarios_sha']==digest(E13/'specs.json') for r in rows+variants)
    panel=load(E13/'specs.json')
    tests={s['seed'] for _,_,s in panel}
    dev={s['seed'] for _,s in load(T13/'dev/specs.json')}
    assert len(tests)==184 and len(dev)==46 and min(tests)>9100000 and max(dev)<9000000
    assert len(load(T13/'rapid/data.json'))==180 and min(s['seed'] for s in load(T13/'rapid/specs.json'))>=9573000
    for g,_,s in panel:
        i=s['seed']
        assert all((i,k) in index for k in VERSIONS)
        assert index[i,'p113']['wbc_calls']==index[i,'p113']['mpc_solves']>0
        if g=='slope':
            assert abs(index[i,'p113']['detected_slope']-s['slope'])<.25
            assert index[i,'p113']['hash']==index[i,'height']['hash']
        if g=='walk':assert index[i,'p111']['hash']==index[i,'p112']['hash']
        if g=='push':assert all('twin_hash' in index[i,k] for k in VERSIONS)
    print('Verified two training checkpoints, reference, splits, 552 main, 316 paired alternatives and 180 follow-up trials')
    reproduction=load(E13/'reproduction.json')
    assert len(reproduction)==35
    for f in reproduction:
        file=E13/'traces'/f['path']
        assert digest(file)==f['sha256']
        with np.load(file,allow_pickle=False) as z:
            key=f['seed'],f['policy']
            assert sha([z[k] for k in ('qpos','qvel','ctrl')])==index[key]['hash']==f['hash']
            np.testing.assert_allclose(z['time'],np.arange(index[key]['n']+1)*DT,atol=1.e-10)
            arr=z['angmom'];q=z['qpos'];u=z['qvel']
            for j in [0,len(q)//2,-1]:
                np.testing.assert_allclose(arr[j],centroid(q[j],u[j],True)[0],atol=1.e-7)
            if key[1] in ('p113','height'):
                assert np.all(np.isfinite(z['mpc_step'])) and np.max(z['dynamics_residual'])<1.e-7
                np.testing.assert_allclose(np.linalg.norm(z['wbc_joint'],axis=1),z['wbc_norm'],atol=1.e-8)
    ext=H13/'film/transfer'
    group=load(H13/'weight13/validation.json')['rows']
    assert len(group)==24 and sum(v['precise'] for v in group)==24
    for row in load(ext/'episodes.json'):
        k=row['family']
        with np.load(ext/'traces'/f'9760000_{k}.npz') as z:
            assert sha([z[i] for i in ('qpos','qvel','ctrl')])==row['hash']
        if k!='p112':
            assert next(v['hash'] for v in group if v['seed']==9760000 and v['id']==int(k=='transfer'))==row['hash']
    bake=load(E13/'bake_check.json')
    assert len(bake['table'])==18 and bake['nframes']==3310 and max(bake[f] for f in ('maxerror','ground_error','gauge_error'))<1.e-5
    assert all(digest(E13/'traces'/x['source'])==x['sha256'] for x in bake['table'])
    for key,trials in load(T13/'speed.json')['raw'].items():
        assert all(r['verified'] and r['steps']==len(r['cycle']) for r in trials),key
    qp();check_dynamics()
    print('Verified 35 + 3 trajectories including raw control fingerprints, gait trials, timing and six Blender scenes.')
if __name__=='__main__':qa()
