"""Recover observations and commands from the public signal contract, without a policy import."""
from pathlib import Path
import sys,os,json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from p207.audit.replay import HERE,T,check,save,digest,read,np,mj
ACT=HERE.parent/'run'
BASE=np.array([0.]*15+[.2,.2,0,1.28,0,0,0,.2,-.2,0,1.28,0,0,0])
SCALE=np.array([.32,.14,.08,.45,.27,.15]*2+[.10,.065,.07]+[.3,.065,.08,.14,.07,.06,.06]*2)
def flip(z):
    new=np.column_stack([z[:,6:12],z[:,:6],z[:,12:15],z[:,22:],z[:,15:22]])
    new[:,[1,2,5,7,8,11,12,13,16,17,19,21,23,24,26,28]]*=-1
    return new
def ease(x):
    y=np.clip(x,0.,1.)
    return y*y*(3-2*y)
def observation(a,c):
    q=a['qpos'][:-1];u=a['qvel'][:-1];times=a['time'][:-1];n=len(q)
    steps=np.arange(n);sg=-1. if c['right'] else 1.
    dx=c['dist']-q[:,0]
    stopping=np.maximum.accumulate((dx<.034)&(steps>60))
    elapsed=np.where(stopping,(steps-np.argmax(stopping))*.02,-1.)
    launch=ease((times-.48)/.24)
    moving=launch*(1.-ease(elapsed/.22))
    phi=np.r_[-.379*np.pi,a['clock'][:-1,0]]
    local=np.diff(q[:,:3],axis=0,prepend=q[:1,:3])*50
    local[:,1]*=sg
    gyro=u[:,3:6]*[sg,1,sg]
    filt=np.zeros((n,5))
    for j,e in enumerate(np.column_stack([local[:,:2],gyro])):
        previous=filt[j-1]
        filt[j]=previous+.23*(e-previous)
    w,x,y,z=q[:,3:7].T
    yaw=np.arctan2(2*(w*z+x*y),1.-2*(y*y+z*z))
    lateral=sg*(c['side']*np.minimum(1.,q[:,0]/c['dist'])-q[:,1])
    core=np.column_stack([40*sg*(w*x+y*z),40*(w*y-x*z),gyro,filt*[3,6,1,1,1],7*sg*yaw,7*lateral,local*[2,5,5]])
    brake=ease((.47-dx)/.44)
    velocity=c['request']*launch*(1.-.65*brake)*(~stopping)
    rate=(c['request']-.4)/.05
    driver=np.column_stack([np.ones(n),ease(times/.45),launch,moving,velocity*2.5,np.full(n,rate),brake,
        ease(elapsed/.5),ease(elapsed/1.55),np.clip(dx/.7,0.,1.),np.minimum(1.,times/1.4),np.sin(phi)*moving,np.cos(phi)*moving])
    phi6=np.outer(phi,np.arange(1,7))
    wave=np.column_stack([np.sin(phi6),np.cos(phi6)])*moving[:,None]
    start=np.exp(-((times[:,None]-np.arange(0,1.85,.065))/.069)**2)
    j,vel,prev=q[:,7:36],u[:,6:35],a['ctrl'][:-1]
    if c['right']:j,vel,prev=map(flip,(j,vel,prev))
    state=np.column_stack([core,driver,wave,wave[:,[0,1,2,6,7,8]]*rate,wave*brake[:,None],start,
        (j-BASE)/SCALE*.28,vel*.10,(prev-BASE)/SCALE*.20])
    return np.clip(state,-3.,3.)
def audit(path,ranges):
    a=read(path)
    c=json.loads(str(a['scenario']));r=json.loads(str(a['result']))
    n=len(a['time'])-1
    check(len(a['assist'])==len(a['source'])==n,'assist count')
    check(np.all(a['assist']==0) and r['assist']==0,'unexpected assistance')
    check(np.all(a['source']=='neural29') and r['source']=='neural29','actor tag')
    weightfile=ACT/(str(a['policy'])+'.npz')
    w=read(weightfile)
    x=observation(a,c)
    f=np.column_stack([x,np.tanh(x@w['W']+w['bias'])])
    mu=f@w['B'];speed=f@w['rate']
    p=-.379*np.pi+np.cumsum(np.where(np.arange(n)>=25,np.clip(speed,.085,.23),0.))
    cmd=BASE+mu*SCALE
    if c['right']:cmd=flip(cmd)
    cmd=np.clip(cmd,*ranges.T)
    residual={}
    for name,pred,raw in [('input',x,a['inputs']),('mean',mu,a['means']),('dphase',speed,a['clock'][:,1]),
                          ('phase',p,a['clock'][:,0]),('ctrl',cmd,a['ctrl'][1:])]:
        check(pred.shape==raw.shape,name+' shape')
        residual[name]=float(np.abs(pred-raw).max())
        check(residual[name]<1e-9,f"{path.name} {name} mismatch {residual[name]}")
    return dict(path=path.relative_to(T).as_posix(),tag=path.stem.split('_',1)[1],sha256=digest(path),seed=c['seed'],
        policy=weightfile.relative_to(T).as_posix(),weights=digest(weightfile),ticks=n,max_error=residual)
if __name__=='__main__':
    from p116.cabinet import build
    ranges=build(x=500.285,y=-.12).actuator_ctrlrange.copy()
    tags=sys.argv[1:] or ['BC','PPO']
    rows=[]
    for tag in tags:
        paths=sorted((HERE.parent/'traces').glob('2176*_'+tag+'.npz'))
        check(len(paths)>0,tag+' missing')
        for path in paths:rows.append(audit(path,ranges))
        print(tag,len(paths),flush=True)
    worst={k:max(r['max_error'][k] for r in rows) for k in rows[0]['max_error']}
    stats=dict(traces=len(rows),commands=sum(r['ticks'] for r in rows),worst=worst,software=digest(Path(__file__)))
    print(stats)
    save(HERE/'release'/'actors.json',dict(**stats,trials=rows))
