"""Independent source integrity check and reproduction from the selected controller parameters."""
from release215 import *
from thigh215 import approach_safe
import hashlib
def check():
    sources=json.loads((DFQ/'source.json').read_text('utf-8-sig'))
    assert len(sources)==15
    for item in sources:
        k=item['path']
        path=DFQ/('g1.urdf' if k.endswith('urdf') else 'meshes/'+Path(k).name if k.endswith('STL') else 'LICENSE')
        data=path.read_bytes()
        assert len(data)==item['size'] and hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==item['sha'],k
    r=approach_safe(json.loads(str(PROFILE['args'])))
    assert not r['touch'] and np.array_equal(PROFILE['ctrl'],r['ctrl'])
    cfg=json.loads((RUN/'final.json').read_text())
    a=Record(export=True).walk().play(soften(np.array(cfg['v']['v'])))
    z=dict(np.load(RUN/'final.npz'))
    q,v,c=map(np.array,zip(*a.states));u,ct,dev,on,grip=map(np.array,zip(*a.samples))
    for k,measured in dict(qpos=q,qvel=v,ctrl=c,ctrl2=u,contacts2=ct,device2=dev,power2=on,grip2=grip).items():
        assert np.array_equal(measured,z[k]),k
    before=dict(np.load(RUN/'take.npz'))
    for k in ['qpos','qvel','device2','power2','grip2','ctrl2']:
        n=1102 if k in ['qpos','qvel'] else 11011
        assert np.array_equal(z[k][:n],before[k][:n])
    assert np.argmax(before['power2'][:,1])//20==np.argmax(z['power2'][:,1])//20
    stats=dict(muJoCo=mj.__version__,numpy=np.__version__,python=sys.version,git_objects=len(sources),exact_replay=True,gait_ticks=804,continuous_ticks=len(q)-1,simulation_steps=len(u)-1,sha256=hashlib.sha256((RUN/'final.npz').read_bytes()).hexdigest(),shared_frames_380_550=True)
    (RUN/'verified.json').write_text(json.dumps(stats,indent=1));print(stats)
if __name__=='__main__':check()
