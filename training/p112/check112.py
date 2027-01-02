"""Read-only integrity, physics, causality, data splits and media verification."""
from select112 import *
from live112 import resolve
from range112 import DIR,laser
from support112 import SUP
def qa():
    freeze=seal()
    assert digest(STORE/'free.npz')==load(STORE/'free.json')['sha256']
    with np.load(STORE/'balance/state.npz') as z:
        assert [int(z[k]) for k in ('iteration','steps','valid_steps')]==[16,159456,47175]
        assert np.linalg.norm(z['best']-z['origin'])>.1 and np.linalg.eigvalsh(z['C']).min()>0
        rng=np.random.default_rng();rng.bit_generator.state=json.loads(str(z['rng']))
        assert freeze['chosen']=='best'
        np.testing.assert_array_equal(weights(),np.clip(z['best'],LOW,HIGH))
    a=load(E12/'specs.json')
    seeds={s['seed'] for _,_,s in a}
    assert len(a)==len(seeds)==136
    dev={s['seed'] for _,s in load(STORE/'dev/specs.json')}
    assert len(dev)==34 and not seeds.intersection(dev) and min(seeds)>8000000
    data=load(E12/'episodes.json')
    assert len(data)==408 and len(load(E12/'variants.json'))==236
    assert len({(x['seed'],x['family']) for x in data})==408
    assert all(x['scenarios_sha']==digest(E12/'specs.json') for x in data)
    index={(x['seed'],x['family']):x for x in data}
    for g,k,s in a:
        if g=='walk':assert len({index[s['seed'],name]['hash'] for name in FAMS})==1
        if g=='slope':assert abs(index[s['seed'],'p112']['detected_slope']-s['slope'])<.25
    # An unannounced change cannot influence an earlier step. With advance notice,
    # a gesture may start at most seven measured control ticks before the command.
    s=resolve(8232000)
    r,_=episode('p112',s);u,_=episode('causal',s)
    start=s['cues'][0][0]
    for key in ('q','u','ctrl'):
        np.testing.assert_array_equal(getattr(r,key)[:start-7+1],getattr(u,key)[:start-7+1])
    assert np.any(r.ctrl[start-6:start+1]!=u.ctrl[start-6:start+1])
    assert announcement([0]*13+[2],0)==None and announcement([0]*12+[2],0)==(2,12)
    s=resolve(8212025)
    r,c=episode('p112',s);u,_=episode('p112',no_push(s))
    t=s['pulses'][0][0]
    np.testing.assert_array_equal(r.q[:t+1],u.q[:t+1])
    np.testing.assert_array_equal(r.ctrl[:t+2],u.ctrl[:t+2])
    assert fingerprint(r)==index[s['seed'],'p112']['hash'] and fingerprint(u)==index[s['seed'],'p112']['twin_hash']
    assert assess(r,u)['step_resumed'] and c.interventions>0
    # The contact model must be restored between panels.
    env=environment('flat');m=env.model;fl=m.opt.disableflags
    quat=m.geom_quat[env._floor].copy()
    for seed in (8252000,8252011):
        s=resolve(seed);r,_=episode('p112',s)
        assert fingerprint(r)==index[seed,'p112']['hash']
        assert int(m.opt.disableflags)==int(fl)
        np.testing.assert_array_equal(m.geom_quat[env._floor],quat)
        assert np.median(np.abs((r.ft[:,:,2]-r.ft[:,:,0]*np.tan(np.deg2rad(s['slope'])))[r.ct]))<.004
    sensor=load(DIR/'freeze.json')
    assert sensor['sensors']==digest(HERE12/'terrain/range_step.py') and sensor['controller']==digest(STORE/'final.npz')
    assert sensor['script']==digest(HERE12/'range112.py') and sensor['specs']==digest(DIR/'specs.json')
    assert len(load(DIR/'episodes.json'))==144
    spec=load(SUP/'lock.json')
    assert spec['support']==digest(HERE12/'support112.py') and spec['script']==digest(HERE12/'support_eval112.py')
    assert spec['model']==digest(SUP/'ankle.npz') and spec['specs']==digest(SUP/'specs.json')
    separate=[{s['seed'] for _,s in load(path)} for path in (SUP/'specs.json',SUP/'dev_specs.json',DIR/'specs.json')]
    assert len(set.union(*separate))==60+24+48 and len(seeds.intersection(set.union(*separate)))==16
    assert len(load(SUP/'episodes.json'))==180
    print('PASS training states and parameter change, splits, 408 main, 236 ablations, 144 range records, 180 support records, causal command prefixes and slope contacts.')
    for folder,count,frames,mp in [(E12,27,2456,HERE12/'film/G1_P112.mp4'),(DIR,12,969,HERE12/'film/range/G1_Range.mp4')]:
        proof=load(folder/'reproduction.json')
        ref={(r['seed'],r['family']):r for r in load(folder/'episodes.json')}
        assert len(proof)==count
        for item in proof:
            src=folder/'traces'/item['path']; assert digest(src)==item['sha256']
            with np.load(src,allow_pickle=False) as z:
                h=hashlib.sha256(b''.join(z[key].tobytes() for key in ('qpos','qvel','ctrl'))).hexdigest()
                assert h==item['hash']==ref[item['seed'],item['policy']]['hash']
                assert (np.diff(z['time'])>0).all() and len(z['angmom'])==len(z['time'])
                for j in range(0,len(z['time']),41):
                    hv,A=centroid(z['qpos'][j],z['qvel'][j],True)
                    np.testing.assert_allclose(hv,z['angmom'][j],atol=1.e-8)
                if item['policy']=='range':assert z['distance_m'].shape==(len(z['time'])-1,3,2,4)
        v=load(mp.parent/'video.json')
        assert digest(mp)==v['sha256'] and v['frames']==v['decoded']==frames
    b=load(E12/'bake_check.json')
    assert b['nframes']==3283 and len(b['table'])==18 and max(b[k] for k in ('maxerror','ground_error','gauge_error'))<1.e-5
    assert (E12/'G1_P112.blend').stat().st_size>1000000 and (HERE12/'film/replay.html').stat().st_size>1000000
    times=load(STORE/'speed.json')
    for k,arr in times['raw'].items():
        assert all(r['verified'] for r in arr)
        assert sum(r['steps'] for r in arr)==times['overview'][k]['steps']
    assert times['overview']['paced']['steps']==1693
    if (STORE/'extra_speed.json').exists():assert all(r['verified'] for r in load(STORE/'extra_speed.json'))
    print('PASS 39 motion hashes and sampled centroidal identities, 2 films, 6 Blender chapters, synchronous timing records.')
if __name__=='__main__':qa()
