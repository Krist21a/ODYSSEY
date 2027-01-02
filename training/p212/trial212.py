"""P212. A single forward physical trajectory. Estimated force is inferred from encoders and gyro."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from learn212 import *
DEPTH12={'press':.003,'medium':.008,'deep':.0125,'slow':.008,'reject':0}
METHODS=('active','fixed','passive','constant','privileged')
def prefix_source(prefix):
    if prefix is None:return prefix203
    def callback(m,d,feet,arr):
        with np.load(prefix) as z:
            u=z['ctrl'][1:-1]
            assert not np.any(z['contacts2'])
        yield from u
    return callback
def sensed(raw,stress='clean'):
    x=np.asarray(raw)
    if stress=='clean':return x
    x=x.copy()
    if stress=='noise':
        rng=np.random.default_rng(212732)
        x[:,:7]+=rng.normal(0,1.e-5,x[:,:7].shape)
        e=rng.normal(0,.00015,x[:,7:14].shape)
        x[:,7:14]+=e;x[:,14:21]+=np.diff(e,axis=0,prepend=0.)
    if stress=='delay':x=x[np.maximum(0,np.arange(len(x))-20)]
    if stress=='shuffled':x=x[np.random.default_rng(44).permutation(len(x))]
    if stress=='masked':x.fill(0.)
    return x
def belief(y):
    p=pred212(y[:1180])
    early_peak=np.convolve(y,np.ones(8)/8,mode='valid').max()
    return p,float(early_peak)
def hint(p,peak):
    return ('probe' if peak<.33 else 'unload' if p[4]>.55 or peak>2.4 else 'advance')
def plan(p,y,kind):
    k=np.convolve(y,np.ones(8)/8,mode='valid')
    if kind=='unload' or k.max()>3.25:return 'reject'
    if kind=='probe':
        if k.max()<.20:return 'medium'
        avg=np.mean(k[-100:])
        return 'deep' if avg>1.35 else 'medium' if avg>.7 else 'press'
    return ACTIONS[int(np.argmax(p[:4]))]
class Task(Roll212):
    def fork(self):
        b=super().fork()
        for name in ('raw','command2','y','updates','warnings'):
            setattr(b,name,getattr(self,name).copy())
        return b
    def begin(self):
        self.sweep(1.,16);self.sweep(.14,102)
        self.first=float(self.d.time)
    def second(self,method,stress):
        y=force212(sensed(self.raw,stress));p,peak=belief(y)
        kind=hint(p,peak);rate=.14
        if method=='active':
            rate={'probe':.46,'unload':-.16,'advance':.22}[kind]
        if method=='privileged':rate=-.16 if oracle(self.c)==4 else .22
        if method=='passive':rate=.52
        if method=='constant':rate=.22
        brake=None
        if method=='active' and kind=='probe':
            for j in range(42):
                self.sweep(rate if brake is None else -.32,1)
                if brake is None:
                    burst=force212(sensed(self.raw,stress)[-10:])
                    if burst.mean()>3.45:brake=j
        else:self.sweep(rate,42)
        y2=force212(sensed(self.raw,stress))
        action='reject' if brake is not None else plan(p,y2,kind)
        if method=='constant':action='medium'
        if method=='privileged':action=ACTIONS[oracle(self.c)]
        self.decision=dict(stage=kind,braking_tick=brake,method=method,stress=stress,probabilities=p.tolist(),prob=float(1-p[4]),action=action,rate=rate,
            first_t=self.first,decision_t=float(self.d.time),probe_start=self.start,estimated_peak=peak,
            probe_peak=self.mon.peak_l,probe_angle=max(x[3] for x in self.sub),pre_power=self.mon.power,
            probe_impulse=sum(self.y)*.002)
        self.force_pred=list(y2)
    def finish(self):
        m,d=self.m,self.d
        action=self.decision['action'];depth=DEPTH12[action]
        J=np.zeros((3,m.nv));mj.mj_jac(m,d,J,None,d.geom_xpos[m.geom('right_palm').id],self.wrist[1])
        A=J[:,28:35];arm=A.T@np.linalg.solve(A@A.T+.003*np.eye(3),np.array([1.,0.,0.]))
        axis=np.zeros(29);axis[22:]=.74*arm;axis[14]=.5;axis[15]=-.44
        for j in (0,6):axis[j]=-.23;axis[j+3]=.47;axis[j+4]=-.24
        lo,hi=m.actuator_ctrlrange.T
        start=self.i;force=0.;trip=False
        def drive(u,phase):
            nonlocal force,trip
            relief=min(.008,max(0.,force-2.5)*.00085)
            u=np.clip(u-axis*relief,lo,hi)
            for j in range(10):self.step212(u)
            self.end(phase)
            stress=self.decision['stress']
            # History ablations target decisions only. Delay and noise also perturb loading feedback.
            estimated=force212(sensed(self.raw,stress)[-10:] if stress in ('noise','delay') else self.raw[-10:])
            self.force_pred.extend(estimated)
            force=float(estimated.mean())
            if phase=='press' and max(estimated)>7.5:
                self.warnings.append([d.time,float(max(estimated))]);trip=True
        if action!='reject':
            for k in range(66):
                self.i=min(self.release-1,self.i+.90)
                z=servo.slow((self.i-start)/max(1.,self.release-1-start))
                u=self.at(self.i);u[22:]+=depth*z*arm
                drive(u,'press')
                if self.i>=self.release-1 or trip:break
        pos=d.ctrl.copy();j=self.release+round(.54*(self.withdraw-self.release))
        if action=='reject' or trip:
            for n in range(1,22):
                drive(pos+(self.commands[j]-pos)*servo.slow(n/21),'retreat')
        else:
            for k in range(self.release,j+1):
                u=self.commands[k].copy();u[22:]+=depth*arm*(1.-servo.slow((k-self.release)/12))
                drive(u,'release')
        for k in range(j+1,len(self.commands)):
            self.tick(self.commands[k],self.phases[k])
    def result(self,dest=None):
        r=self.score();r.update(self.decision)
        budget=r['peak']<=20 and r['impulse']<=2.5
        r.update(lever_peak_N=r['peak'],impulse_l=r['impulse'],safe_success=bool(r['success'] and budget),
            safe=bool(not r['power'] and r['stable'] and r['clear'] and not r['fall'] and budget),cleared=r['clear'],
            power_on=r['power_t'],tripped=bool(self.warnings),protect=self.warnings,events=self.mon.events,opened=r['door'],
            seed=self.c['seed'],locked=self.c['locked'],arrival=not bool(r['fall']))
        if dest:
            q,v,u,phase,down,wrist,com,motor=map(np.asarray,zip(*self.rows));s=np.array(self.sub)
            u2=np.concatenate([u[:1],np.repeat(u[1:],10,axis=0)])
            k0=round(self.start/.002)+1;u2[k0:k0+len(self.command2)]=self.command2
            assert len(u2)==len(s)
            np.savez_compressed(dest,qpos=q,qvel=v,ctrl=u,ctrl2=u2,phase=phase,time=.02*np.arange(len(q)),
                contact=down,wrists=wrist,com=com,actuator_force=motor,contacts2=s[:,:2],device2=s[:,2:4],
                power2=s[:,4:].astype(bool),time2=.002*np.arange(len(s)),scenario=json.dumps(self.c,default=serial),
                result=json.dumps(r,default=serial),decision_t=r['decision_t'],prob=r['prob'],action=r['action'],
                force_pred=self.force_pred,obs_time=self.start+.002*np.arange(1,len(self.raw)+1),obs=self.raw,policy='P2.1.2 '+r['method'])
        return r
def run212(case,template_path=FIXED,method='active',dest=None,prefix=None,stress='clean'):
    if method not in METHODS:raise ValueError(method)
    a=Task(case,template_path,prefix_source(prefix));a.begin();a.second(method,stress);a.finish()
    return a.result(dest)
def devcase(c):
    a=Task(c);a.begin()
    out={}
    for method in ('active','fixed'):
        s=a.fork();s.second(method,'clean');s.finish();out[method]=s.result()
    put(D12/'dev'/(key212(c)+'.json'),dict(case=c,methods=out))
    r=out['active']
    return key212(c),r['stage'],r['action'],r['success'],round(r['peak'],2),round(float(r['impulse']),2),round(float(r['max_angle']),3)
if __name__=='__main__':jobs212(devcase,list(conditions('dev')),3,'dev')
