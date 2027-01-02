from core207 import *
from functools import lru_cache
@lru_cache(None)
def shared():return world()
def replay(path):
    m,feet=shared()
    with np.load(path) as a:
        c=json.loads(str(a['scenario']));r=json.loads(str(a['result']))
        q=a['qpos'];u=a['ctrl'];v=a['qvel'];ct=a['contact'].any(2);f=a['feet'].mean(2);t=a['time']
        d=reset(m,feet,c)
        assert np.array_equal(q[0],d.qpos) and np.array_equal(u[0],d.ctrl) and len(q)==len(v)==len(u)
        for i in range(1,len(q)):
            d.ctrl[:]=u[i];mj.mj_step(m,d,nstep=10)
            assert np.array_equal(q[i],d.qpos) and np.array_equal(v[i],d.qvel)
        stop=r['approach_done'] or t[-1]
        inds=[(i,j) for i in range(51,len(q)) for j in range(2) if t[i]<stop-.75 and ct[i,j] and not ct[i-4:i,j].any()]
        assert len(inds)>2
        gaps=[f[i,j,0]-f[i,1-j,0] for i,j in inds];dur=np.diff([i*.02 for i,j in inds])
        return dict(path=path.name,n=r['steps'],seed=c['seed'],requested=c['request'],cruise=r['cruise'],step_cm=100*np.median(gaps),cadence=60./np.median(dur),cv=np.std(dur)/np.mean(dur),cross=r['max_x']>=19.95,arrival=r['arrival'],fall=r['fall'],success=r['success'],strict=r['end_in_gate'] and r['stable'],yaw=heading(q[-1]),error=r['position_error'],exact=True)
if __name__=='__main__':
    for tag in ['Mild20','Fast20','Match20']:
        paths=sorted((D/'traces').glob('*_'+tag+'.npz'));assert len(paths)==100
        with ProcessPoolExecutor(9) as ex:
            a=list(ex.map(replay,paths))
            put(D/'extra'/f'{tag}_verified.json',a)
            print(tag,len(a),sum(r['success'] for r in a),sum(r['strict'] for r in a),sum(r['fall'] for r in a),[np.median([r[k] for r in a]) for k in ['cruise','step_cm','cadence']],flush=True)
