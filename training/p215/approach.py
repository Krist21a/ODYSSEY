from hand215 import *
sys.path.insert(0,str(T/'p208'))
import eval208 as walk
Z=dict(np.load(BASE/'take.npz'))
def approach(dist=5.15,side=0,case=None,flex=0,lean=0,swing=0,speed=.405):
    m,d,mon,feet,x,y=world(case=case)
    c=walk.case(SCENE['seed'],speed,dist);c['side']+=side
    net=walk.brain('Balance')
    st=walk.BrakeState({**c,'brake_mode':int(net.w['mode'])})
    cmds=[d.ctrl.copy()]
    for i in range(804):
        obs=st.sense(d.qpos[:36],d.qvel[:35],d.ctrl[:29],i)
        da,dr=walk.motor(st,obs,i,d.qpos[:36],net.w['synergy'])
        mu,k=net.predict(net.features(obs));st.tick(i,k+dr)
        cmd=walk.ST+(mu+da)*walk.SC
        if st.r:cmd=walk.mirror(cmd)
        w=min(1.,(i+1)/23.,max(0,(755-i)/80))
        cmd[22]+=swing*w;cmd[23]+=lean*w
        d.ctrl[:29]=np.clip(cmd,*m.actuator_ctrlrange[:29].T)
        d.ctrl[29:]=np.minimum((i+1)*.006,np.array([1.24,.08,flex,flex,flex,flex]))
        cmds.append(d.ctrl.copy())
        for j in range(10):mj.mj_step(m,d);mon.step(d)
        mj.mj_fwdPosition(m,d)
        if d.qpos[2]<.56:break
    return m,d,mon,feet,x,y,cmds,st.stop
def test(args):
    m,d,a,feet,x,y,cmd,stop=approach(*args)
    err=d.qpos[:36]-Z['qpos'][804,:36]
    return (args,stop,len(cmd),round(d.qpos[2],3),np.round(err[:7],4),round(np.linalg.norm(err[7:]),3),round(np.linalg.norm(cmd[-1][:29]-Z['ctrl'][804]),3),a.peak)
if __name__=='__main__':
    print(test((5.15609,.00423,None,.03705)))
