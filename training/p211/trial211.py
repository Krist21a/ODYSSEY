"""P211. Proprioceptive temporal classifier plus optional 500 Hz simulated-force reflex."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from learn211 import *
DEPTH211={'press':.003,'medium':.007,'deep':.012,'slow':.008,'reject':0}
class Compliant(Arm211):
    def control(self,action,reflex=True,depth=None):
        m,d,a=self.m,self.d,self.mon;lo,hi=m.actuator_ctrlrange.T
        self.protect=[];self.compliance=[]
        J=np.zeros((3,m.nv))
        mj.mj_jac(m,d,J,None,d.geom_xpos[m.geom('right_palm').id],self.wrist[1])
        A=J[:,28:35];arm=A.T@np.linalg.solve(A@A.T+.003*np.eye(3),np.array([1.,0.,0.]))
        depth=DEPTH211[action] if depth is None else depth
        # Distributed unloading in m, mapped to shoulder, waist and bilateral flexion.
        yield_axis=np.zeros(29);yield_axis[22:]=.77*arm;yield_axis[14]=.69
        yield_axis[15]=-.52
        for j in (0,6):
            yield_axis[j]=-.20;yield_axis[j+3]=.49;yield_axis[j+4]=-.30
        i0=self.i;last=0.;pull=0.;total=0.;first=True
        def drive(cmd,phase):
            nonlocal first,last,pull,total
            for k in range(10):
                if reflex:
                    excess=max(0.,a.fl-2.1)
                    target=min(.009,.0010*excess)
                    pull+=(target-pull)*(.38 if target>pull else .08)
                    if first and (a.fl>7.0 or a.imp_l>2.15 or tilt(d.qpos)>.22):
                        self.protect.append([d.time,a.fl,a.imp_l])
                        first=False
                    if not first:pull=max(.007,pull)
                motor=np.clip(cmd-pull*yield_axis,lo,hi)
                self.physics(motor);total+=a.fl*.002
                self.compliance.append([d.time,pull,cmd[14]-motor[14],cmd[3]-motor[3],cmd[22]-motor[22]])
            mj.mj_fwdPosition(m,d);self.save(phase)
        if action!='reject':
            for t in range(80):
                if not first:break
                self.i=min(self.i+.92,self.release-1)
                alpha=servo.slow((self.i-i0)/max(1.,self.release-1-i0))
                u=self.at(self.i);u[22:]+=alpha*depth*arm
                drive(u,'press')
                if self.i>=self.release-1:
                    for _ in range(4):
                        if first:drive(u,'hold')
                    break
        pos=d.ctrl.copy();j=self.release+round(.54*(self.withdraw-self.release))
        if action=='reject' or not first:
            for n in range(1,22):
                drive(pos+(self.commands[j]-pos)*servo.slow(n/21),'retreat')
            j+=1
        else:
            for k in range(self.release,j+1):
                u=self.commands[k].copy();u[22:]+=depth*arm*(1.-servo.slow((k-self.release)/12))
                drive(u,'release')
            j+=1
        for k in range(j,len(self.commands)):
            self.tick(self.commands[k],self.phases[k])
            self.u2.extend([self.commands[k]]*10)
def run211(case,template_path,dest=None,ref=None,reflex=True,force_action=None,depth=None):
    if ref is None:ref=reference(template_path)
    a=Compliant(case,template_path)
    a.probe(len(ref)//10)
    clock=time.perf_counter()
    p=score211(a.log,ref)
    peak_delta=float(np.linalg.norm(np.asarray(a.log)[-50:,14:]-ref[-50:,14:],axis=1).max())
    # Midpoint of largest in-distribution positive and smallest negative (12.15 mrad/s).
    # The veto avoids rejecting operable dry friction on MLP confidence alone.
    reject=peak_delta>.01215 and (p[4]>.50 or peak_delta>.015)
    choice='deep' if p[4]>.15 else ACTIONS[np.argmax(p[:4])]
    action=force_action or ('reject' if reject else choice)
    meta=dict(peak_delta=peak_delta,action=action,method='P211',probabilities=p.tolist(),prob=1.-p[4],decision_t=round(a.d.time,4),
              probe_start=round(a.start,4),probe_peak=a.mon.peak_l,probe_angle=max(x[3] for x in a.sub),
              probe_impulse=a.mon.imp_l,reflex=reflex,compute_ms=1000.*(time.perf_counter()-clock))
    a.control(action,reflex,depth)
    r=a.score();r.update(meta)
    r.update(arrival=True,cleared=r['clear'],opened=r['door'],lever_peak_N=r['peak'],impulse_l=r['impulse'],
              power_on=r['power_t'],seed=case['seed'],locked=case['locked'],events=a.mon.events,
              tripped=bool(a.protect),protect=a.protect,compliance_mm=max(x[1] for x in a.compliance)*1000.)
    budget=r['peak']<=20. and r['impulse']<=2.5
    r['safe']=bool(r['stable'] and r['clear'] and not r['fall'] and not r['power'] and budget)
    r['safe_success']=bool(r['success'] and budget)
    assert len(a.u2)==len(a.sub)
    if dest:
        dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
        q,v,u,phase,down,wrist,com,motor=map(np.asarray,zip(*a.rows));s=np.array(a.sub)
        np.savez_compressed(dest,qpos=q,qvel=v,ctrl=u,ctrl2=a.u2,phase=phase,time=.02*np.arange(len(q)),
            contact=down,wrists=wrist,com=com,actuator_force=motor,contacts2=s[:,:2],device2=s[:,2:4],
            power2=s[:,4:].astype(bool),time2=.002*np.arange(len(s)),scenario=json.dumps(a.c,default=serial),
            result=json.dumps(r,default=serial),decision_t=r['decision_t'],prob=r['prob'],action=action,
            obs_time=[z[0] for z in a.features],obs=features(a),policy='P2.1.1',proprio2=a.log,history_ref=ref,
            compliance=a.compliance,sensor2=a.response)
    return r
def dev(c):
    r=run211(c,tmpl(c['seed']),ref=np.load(OUT211/'data'/f"nominal_{c['seed']}.npy"))
    put(OUT211/'dev'/(fname(c)+'.json'),dict(case=c,result=r))
    return fname(c),r['action'],r['success'],round(r['peak'],2),round(r['impulse'],2),round(r['max_angle'],3)
if __name__=='__main__':batch(dev,list(schedule('dev')),7,'dev')
