"""Run the frozen approach from the actual calibrated start, checking all 804 outputs."""
from join import *
if __name__=='__main__':
    z=np.load(F/'take.npz')
    scenario=json.loads(str(z['scenario']))
    m,d,mon,feet,x,y=work.config(scenario)
    c=walk.case(scenario['seed'],scenario['request'],5.15)
    net=walk.brain('Balance')
    st=walk.BrakeState({**c,'brake_mode':int(net.w['mode'])})
    ticks=round(json.loads(str(z['result']))['handoff']*50)
    q,v,u=z['qpos'],z['qvel'],z['ctrl']
    delta=np.zeros(3)
    for i in range(ticks):
        obs=st.sense(d.qpos,d.qvel,d.ctrl,i)
        da,dr=walk.motor(st,obs,i,d.qpos,net.w['synergy'])
        mu,k=net.predict(net.features(obs));st.tick(i,k+dr)
        cmd=walk.ST+(mu+da)*walk.SC
        if st.r:cmd=walk.mirror(cmd)
        d.ctrl[:]=np.clip(cmd,*m.actuator_ctrlrange.T)
        for j in range(10):
            mj.mj_step(m,d);mon.step(d)
            assert not (mon.fd or mon.fl)
        mj.mj_fwdPosition(m,d)
        delta=np.maximum(delta,[abs(d.ctrl-u[i+1]).max(),abs(d.qpos-q[i+1]).max(),abs(d.qvel-v[i+1]).max()])
    names=[T/'p208/run/Balance.npz',Path(work.FIXED),T/'p213/run/film/2533100_P205_normal_P213.npz',T/'p116/cabinet.py',T/'p114/stage/grade.py',T/'p114/post/cards114.py',T/'p114/post/cut114.py',T/'p20/film/plan.json',T.parent/'ASTERIA/assets/unitree_g1/g1.xml',T.parent/'ASTERIA/blender/Solitude.blend']
    names+=sorted((T/'p213/run/weights').glob('choose*.npz'))
    names+=sorted({Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m,'__file__',None) and Path(m.__file__).resolve().is_relative_to(T) and str(m.__file__).endswith('.py')})
    print(ticks,delta,work.FIXED,st.stop,flush=True)
    assert not delta.any()
    save(F/'actor.json',dict(ticks=ticks,delta_ctrl_qpos_qvel=delta,brake=st.stop,approach=c,scenario=scenario,dependencies={p.relative_to(T.parent).as_posix():sha(p) for p in names}))
