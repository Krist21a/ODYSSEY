"""Read-only release check. Does not retrain, render or change stored timings."""
from learn import *
import subprocess
from arm.audit import audit
def call(*args):
    subprocess.run([sys.executable,'-B','-u',*args],cwd=T,check=True)
def main():
    base.verify();frozen()
    conf=read(RUN/'eval/protocol.json');specs=read(RUN/'cases.json')
    assert conf['hashes']==sources() and conf['selected']==sha(D/'frozen.npz')
    with np.load(D/'state.npz') as cp, np.load(D/'frozen.npz') as chosen:
        assert int(chosen['index'])==read(D/'selection.json')['best']
        assert int(cp['it'])==int(chosen['updates']) and int(cp['steps'])==int(chosen['steps'])
        print('fit',int(cp['it']),'updates',int(cp['episodes']),'rollouts',int(cp['steps']),'steps')
    protocol=read(HERE/'research/replays.json')
    assert protocol['verified']==62 and protocol['source']==sha(RUN/'eval/results.json')
    assert protocol['protocol']==sha(RUN/'eval/protocol.json')
    extras=read(HERE/'research/extra_audit.json')
    assert extras['count']==86
    for group,records in [('eval',protocol['recordings']),('extra',extras['checks'][:32]),('probe',extras['checks'][32:])]:
        for rec in records:
            assert rec['verified'] and rec['source_sha256']==sha(RUN/group/'traces'/rec['source'])
            assert rec['max_state_error']==rec['max_force_error_N']==0
    print('main + supplementary',62+86,'recordings checked against prior 2 ms replays')
    film=HERE/'film';a=film/'take.npz';b=HERE/'twins/blocked.npz'
    x=read(film/'take.json');pair=read(HERE/'twins/pair.json')
    assert x['case']['seed']==pair['seed'] and pair['controller']==x['controller_sha256']==conf['selected']
    for i,path in enumerate([a,b]):
        data=audit(path)
        assert data==pair['traces'][i]
        assert data['power']==(not i) and data['stable'] and data['cleared']
        if not i:assert data==read(film/'audit.json')
        print('Actuator replay',path.name,data['substeps'],'steps',data['events_s'])
    with np.load(RUN/'eval/traces'/x['selection']['filename']) as orig,np.load(a) as take:
        for key in ('ctrl','qpos','qvel','contacts2','device2','power2','phase','feet','com','contact','wrists'):
            assert np.array_equal(orig[key],take[key][:len(orig[key])])
        f=int(np.flatnonzero(take['power2'][:-1:20,1])[0])
    reg=read(film/'registered.json');raw=read(film/'raw.json')
    assert reg['scene']==sha(film/'FirstLight.blend') and not reg['unpacked_images']
    assert reg['source']==raw['source']==sha(a) and reg['plan']==raw['plan']==sha(film/'plan.json')
    assert raw['frames']==list(range(293,378)) and len(raw['checks'])>=4
    assert reg['lights']['Mains indicator']==min(reg['lights'].values())==f
    assert reg['max_pivot_px']<.1 and reg['deck_max_mm']<3. and not reg['deck_hits']
    assert max(max(r['robot_max_px'],r['fixture_max_px']) for r in raw['checks'])<.1
    print('scene and cameras checked, power at frame',f)
    call('p115/verify115.py')
    call('p20/evidence.py','--check')
    call('p20/film/foley.py','--check')
    call('p20/film/cut.py','--check')
    print('FIRST LIGHT checks passed')
if __name__=='__main__':main()
