"""Recompute every actor output from observations, independent of the dynamics replay."""
from eval208 import *
@lru_cache(None)
def limits():return plant()[0].actuator_ctrlrange.T
def check(p):
    with np.load(p) as a:
        c=json.loads(str(a['scenario']));q=a['qpos'];u=a['qvel'];ctrl=a['ctrl'];tag=str(a['policy'])
        w=brain(tag);z=w.w['synergy'];s=BrakeState({**c,'brake_mode':int(w.w['mode'])})
        assert not a['assist'].any() and np.all(a['source']=='style208')
        assert json.loads(str(a['result']))['hash']==hashlib.sha256(q.tobytes()).hexdigest()
        xlog=a['inputs'];means=a['means'];clock=a['clock'];j=len(ctrl)-1
        assert len(q)==j+1 and len(clock)==j and c['seed']==int(p.name.split('_')[0])
        err=np.zeros(4)
        for i in range(j):
            x=s.sense(q[i],u[i],ctrl[i],i);da,dr=motor(s,x,i,q[i],z);mu,k=w.predict(w.features(x));mu+=da;k+=dr;s.tick(i,k)
            cmd=ST+SC*mu
            if s.r:cmd=mirror(cmd)
            err=np.maximum(err,[np.abs(x-xlog[i]).max(),np.abs(mu-means[i]).max(),np.abs([s.p-clock[i,0],k-clock[i,1]]).max(),np.abs(np.clip(cmd,*limits())-ctrl[i+1]).max()])
        assert err.max()<1e-10,(p,err)
        return dict(trial=p.name,actions=j,error=err,weights=hashlib.sha256((O/(tag+'.npz')).read_bytes()).hexdigest())
if __name__=='__main__':
    paths=sorted((D8/'traces').glob('*.npz'));assert paths
    with ProcessPoolExecutor(5) as ex:rows=list(ex.map(check,paths))
    out=dict(trials=len(rows),actions=sum(x['actions'] for x in rows),max_error=np.max([x['error'] for x in rows],axis=0))
    print(out);put(O/'verified.json',dict(**out,rows=rows))
