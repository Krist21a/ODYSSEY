"""Jittered free-base fixture tests with original P1.13. No environment writes after reset."""
import sys,time
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from walk20 import *
from p116.cabinet import build,Monitor
from p20.arm.servo import Arm

def run(seed=2015010,dx=0.,dy=0.,angle=0.,resistance=1.,params=None,verbose=True,capture=False,locked=False,gravity=9.81,mode='work',outname='stand',mu=.6):
    X=.285+dx;Y=-.12+dy
    m=build(X,Y,resistance,locked,gravity);d=mj.MjData(m)
    env=G1Env(gravity);env.reset(seed,False)
    m.geom_friction[env._feet,0]=mu
    mj.mj_resetDataKeyframe(m,d,m.key('stand').id)
    d.qpos[:36]=env.data.qpos;d.qvel[:35]=env.data.qvel
    mj.mju_quatIntegrate(d.qpos[3:7],np.array([0.,0.,angle]),1.)
    mj.mj_forward(m,d);mon=Monitor(m);state=view(d)
    c=control('p113',m,d);a=None;rows=[]
    q=d.qpos;record=[];times=[];sub=[];peak_depth=0.;bad=set();w=np.empty(6);both=[];prev='';last=999
    for k in range(720):
        u=policy_target(c,state,env.stand)
        if k==75 and mode!="idle":a=Arm(m,d,mon,X,Y-.198 if mode=="near" else Y,params)
        if a:
            t=time.perf_counter_ns()
            if mode=='abort' and mon.opened:a.abort=True
            u=a.act(u);times.append((time.perf_counter_ns()-t)*1.e-6)
        d.ctrl[:]=np.clip(u,*m.actuator_ctrlrange.T)
        for _ in range(10):
            mj.mj_step(m,d);mon.step(d)
            if capture:sub.append([d.time,mon.fd,mon.fl,mon.door,mon.lever,int(mon.power)])
            for contact in d.contact:
                g1,g2=contact.geom
                if not (g1 in mon.hands or g2 in mon.hands):continue
                if g1 not in mon.doors|mon.levers|mon.hands:bad.add(m.geom(g1).name)
                if g2 not in mon.doors|mon.levers|mon.hands:bad.add(m.geom(g2).name)
                peak_depth=min(peak_depth,contact.dist)
        mj.mj_fwdPosition(m,d)
        t=np.zeros(m.ngeom,dtype=bool);f=m.geom('floor').id
        pairs=d.contact.geom
        t[pairs[pairs[:,1]==f,0]]=True;t[pairs[pairs[:,0]==f,1]]=True
        both.append(bool(t[env._feet].any(axis=1).all()))
        phase=a.phase if a else 'idle'
        xyz=a.kin.hand(d)[0] if a else np.zeros(3)
        target=a.goal+a.origin if a else np.zeros(4)
        rows.append([d.time, *q[:3],yaw(q),tilt(q),mon.door,mon.lever,mon.fd,mon.fl,mon.power,*xyz,*target])
        if capture:record.append((d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),phase))
        if verbose and (phase!=prev or k%10==0 and a):
            print(k,phase,f't={d.time:.2f}',q[:3].round(3),round(tilt(q),3),np.round(xyz,3),np.round(target[:3],3),np.round([mon.door,mon.lever,mon.fd,mon.fl],3),flush=True)
        prev=phase
        if a and a.done and last==999:last=k+60
        if fall(q) or k>=last or (mode=='idle' and k>=544):break
    if capture:
        qq,vv,uu,ss=zip(*record)
        np.savez_compressed(D/(outname+'.npz'),substep=np.asarray(sub),support=np.asarray(both),qpos=np.array(qq),qvel=np.array(vv),ctrl=np.array(uu),phase=ss,telemetry=np.array(rows))
    rr=np.array(rows)
    result=dict(mode=mode,mu=mu,other_contacts=sorted(bad),palm_penetration_mm=-1000*peak_depth,dual_contact_final=float(np.mean(both[-50:])),seed=seed,dx=dx,dy=dy,angle=angle,resistance=resistance,gravity=gravity,locked=locked,stop=float(d.time),fall=bool(fall(q)),open=mon.opened,door=mon.door,lever=mon.lever,light=mon.power,peak=mon.peak,peak_d=mon.peak_d,peak_l=mon.peak_l,events=mon.events,phases=a.times if a else {},p99_ms=float(np.quantile(times,.99)) if times else 0.,peak_tilt=rr[:,5].max(),final_tilt=tilt(q),final_velocity=np.linalg.norm(d.qvel[:2]),final_delta=q[:2].tolist(),over20=int((np.array(times)>20).sum()))
    return result
if __name__=='__main__':
    out=run(capture=True);put(D/'stand.json',out);print(out)
