"""Use the frozen P208 actor online through the approach; replay just its control sequence into the native P213 handoff."""
from layout import *
import time
sys.path[:0]=[str(T/'p208'),str(T/'p213')]
import eval208 as walk
import run213 as work
import mujoco as mj
from concurrent.futures import ProcessPoolExecutor
def trial(job):
    seed,tag,dist=job
    base=T/'p213/run/film/2533100_P205_normal_P213.npz'
    c=json.loads(str(np.load(base)['scenario']))
    c.update(walk.case(seed,.405,dist));c.update(mode='work',gait='P208_'+tag,flat=False)
    m,d,mon,feet,x,y=work.config(c)
    policy=walk.brain(tag);st=walk.BrakeState(c);z=policy.w['synergy']
    a=[d.ctrl.copy()];label=['init'];touch=[]
    for i in range(1150):
        obs=st.sense(d.qpos,d.qvel,d.ctrl,i);da,dr=walk.motor(st,obs,i,d.qpos,z)
        mu,k=policy.predict(policy.features(obs));st.tick(i,k+dr)
        cmd=walk.ST+(mu+da)*walk.SC
        if st.r:cmd=walk.mirror(cmd)
        d.ctrl[:]=np.clip(cmd,*m.actuator_ctrlrange.T)
        for _ in range(10):
            mj.mj_step(m,d);mon.step(d);touch.append((mon.fd,mon.fl))
        mj.mj_fwdPosition(m,d);a.append(d.ctrl.copy());label.append('settle' if st.stop>=0 else 'approach')
        if walk.fail(d.qpos) or (st.stop>=0 and i-st.stop>=105):break
    rec=dict(seed=seed,tag=tag,dist=dist,x=d.qpos[0],miss=np.linalg.norm(d.qpos[:2]-[dist,c['side']]),walk_stop=st.stop,steps=i+1)
    if walk.fail(d.qpos) or st.stop<0 or np.any(touch) or rec['miss']>.06:return rec
    key=f'{tag}_{seed}_{dist:.2f}'
    pref=F/'attempts'/(key+'_walk.npz');path=F/'attempts'/(key+'.npz')
    np.savez_compressed(pref,ctrl=a,phase=label,contacts2=touch)
    try:
        r=work.episode13(c,path,prefix=pref)
        with np.load(path) as take:
            np.testing.assert_array_equal(take['qpos'][len(a)-1],d.qpos)
            r['peak_door']=float(take['contacts2'][:,0].max())
        rec.update(result=r,key=key)
    except Exception as e:rec.update(error=repr(e))
    return rec
if __name__=='__main__':
    (F/'attempts').mkdir(exist_ok=True)
    jobs=[(2188000+i,tag,dist) for dist in [5.15,4.,5.45] for i in [5,3,0,7,4,8] for tag in ['Balance','New']]
    with ProcessPoolExecutor(6) as pool:
        rows=[]
        for r in pool.map(trial,jobs):
            rows.append(r);save(F/'attempts.json',rows)
            v=r.get('result',{});print(r['tag'],r['seed'],r['dist'],round(r['miss'],3),r.get('error',''),*[v.get(k) for k in ['door','power','safe_success','fall','peak','peak_door','power_t']],flush=True)
