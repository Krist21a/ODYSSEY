"""P2.1.4 / ten independent neural servo compensators.

Only actuator commands enter the simulation. The pulse generator is a position
reference, not a trajectory written to the robot. In this calibration, no
cabinet interaction or object manipulation is being learned.
"""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
from pathlib import Path
import argparse,json,time,hashlib,sys
import numpy as np
import mujoco as mj
from hand214 import world, HERE
D=HERE/'digits'
D.mkdir(exist_ok=True)
OPEN=np.array([-.41,-.17,-.09,.045,-.10,.06,-.12,.065,-.10,.08])
NAMES=('thumb','index','middle','ring','little')
Q=slice(36,46);V=slice(35,45);U=slice(29,39)
SEED=214110
CAP=.095
RATE=50
METRIC='joint RMS tracking error at control interval ends, radians'
TRAIN=tuple(range(141400,141406))
DEV=(141500,141501)
TEST=tuple(range(141700,141708))
ARM=np.array([.26,-.22,-.02,-.41,.08,0,-.10])

def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def report(filename,values):
    (D/filename).write_text(json.dumps(values,indent=2,ensure_ascii=False,default=lambda x:x.tolist(),allow_nan=False),encoding='utf8')

def ease(x):
    u=np.clip(x,0,1)
    return u**3*(10+u*(-15+6*u))

def target(seed):
    rng=np.random.default_rng(seed)
    arm=ARM+rng.uniform(-1,1,7)*np.array([.10,.075,.10,.15,.22,.14,.14])
    # Each finger and each hinge can be commanded in isolation, followed by
    # multi-joint probes. Never activate full opposing closures in free air.
    n=410
    arr=np.zeros((n+1,10))
    t=np.arange(n+1)
    for j in range(10):
        start=32+rng.integers(0,15)
        while start<n-30:
            ramp=int(rng.integers(15,35))
            end=start+int(rng.integers(1,12))
            val=rng.uniform(.14,.59 if j%2==0 else .82)
            if rng.random()<.29:val=-val*.42
            if j in (0,1):val*=.50
            if j in (6,7):val*=.66
            arr[:,j]+=val*(ease((t-start)/ramp)-ease((t-end-ramp)/ramp))
            start=end+2*ramp+int(rng.integers(16,52))
    arr*=ease((n-t)/32)[:,None]
    # Conservative planar free-space envelope, including thumb opposition.
    reach=arr[:,:2]@[.121,.06]+np.maximum(arr[:,4:6]@[.093,.045],arr[:,6:8]@[.087,.042])
    arr[:,[0,1,4,5,6,7]]*=np.minimum(1.,.068/np.maximum(reach,.001))[:,None]
    arr+=ease(t/32)[:,None]*OPEN
    return arr,arm,np.full(n+1,'random')

def demonstration():
    n=570
    arr=np.zeros((n+1,10));t=np.arange(n+1)
    phase=np.full(n+1,'lift',dtype='<U18')
    arr+=ease(t/52)[:,None]*OPEN
    for j,name in enumerate(NAMES):
        start=80+70*j
        bend=ease((t-start)/27)-ease((t-start-38)/27)
        arr[:,2*j:2*j+2]+=bend[:,None]*np.array([[.405,.22],[.70,.86],[.63,.71],[.426,.54],[.67,.82]][j])
        phase[(t>=start)&(t<start+70)]=name
    phase[(t>=430)&(t<530)]='opposition'
    phase[t>=530]='release'
    pinch=ease((t-437)/36)-ease((t-499)/34)
    arr+=pinch[:,None]*np.array([.329,.16,.146,.17,.169,.195,.186,.17,.195,.211])
    return arr,ARM.copy(),phase

def isolation():
    n=610
    t=np.arange(n+1);arr=np.zeros((n+1,10));phase=np.full(n+1,'lift',dtype='<U18')
    arr+=ease(t/52)[:,None]*OPEN
    for j in range(10):
        start=80+52*j
        arr[:,j]+=([.45,.35,.61,.74,.61,.74,.54,.64,.59,.72][j])*(ease((t-start)/21)-ease((t-start-26)/21))
        phase[(t>=start)&(t<start+52)]=NAMES[j//2]+('_base' if j%2==0 else '_tip')
    return arr,ARM.copy(),phase

# Shared architecture, independent sets of parameters for each hinge.
# All outputs are bounded residuals on top of ordinary position actuators.
def init():
    rng=np.random.default_rng(SEED)
    p=[rng.normal(0,.31,(10,6,14)),np.zeros((10,14)),np.zeros((10,14)),np.zeros(10)]
    return {'p':p,'m':[np.zeros_like(x) for x in p],'v':[np.zeros_like(x) for x in p],
            'step':0,'epoch':0,'best':1e10,'rng':rng}

def save(name,st):
    payload={k+str(i):a for k in ('p','m','v') for i,a in enumerate(st[k])}
    tmp=D/(name+'.part.npz')
    np.savez_compressed(tmp,**payload,step=st['step'],epoch=st['epoch'],best=st['best'],
           cap=CAP,rng=json.dumps(st['rng'].bit_generator.state),seed=SEED,train=TRAIN,dev=DEV,test=TEST,
           scale=np.array([1.,.025,.025,.055,2.,.2]),model_sha256=sha(HERE/'hand214.py'))
    tmp.replace(D/(name+'.npz'))

def load(name):
    st=init()
    with np.load(D/(name+'.npz')) as z:
        assert float(z['cap'])==CAP and str(z['model_sha256'])==sha(HERE/'hand214.py')
        for k in ('p','m','v'):st[k]=[z[k+str(i)] for i in range(4)]
        for k in ('step','epoch','best'):st[k]=z[k].item()
        st['rng'].bit_generator.state=json.loads(str(z['rng']))
    return st

def forward(p,X):
    A,b,c,e=p
    h=np.tanh(np.einsum('nji,jik->njk',X,A)+b)
    return np.tanh(np.einsum('njk,jk->nj',h,c)+e),h

def lossgrad(p,X,Y):
    pred,h=forward(p,X)
    g=2*(pred-Y)*(1-pred**2)/Y.size
    B=(1-h**2)*p[2]*g[...,None]
    grad=[np.einsum('nji,njk->jik',X,B),B.sum(0),np.einsum('njk,nj->jk',h,g),g.sum(0)]
    return float(np.mean((pred-Y)**2)),grad

def fit(st,X,Y,passes=4):
    loss=[]
    for _ in range(passes):
        order=st['rng'].permutation(len(X))
        for start in range(0,len(order),96):
            batch=order[start:start+96]
            err,grad=lossgrad(st['p'],X[batch],Y[batch]);loss.append(err)
            st['step']+=1;s=st['step']
            for a,m,v,g in zip(st['p'],st['m'],st['v'],grad):
                m*=.90;m+=.10*g;v*=.999;v+=.001*g*g
                a-=.006*(m/(1-.9**s))/(np.sqrt(v/(1-.999**s))+1.e-8)
    return float(np.mean(loss))

def collect(data,st=None):
    m,d,mon,feet,x,y=world()
    assert m.nu==39 and m.opt.timestep==.002 and m.jnt_type[0]==mj.mjtJoint.mjJNT_FREE
    assert np.all(m.jnt_qposadr[m.actuator_trnid[U,0]]==np.arange(36,46))
    ref,arm,phase=data
    lo,hi=m.actuator_ctrlrange[U].T
    n=len(ref)
    wrist=m.body('right_wrist_yaw_link').id
    q=np.empty((n,m.nq));v=np.empty((n,m.nv));u=np.empty((n,m.nu));tips=np.empty((n,3));rot=np.empty((n,9))
    X=np.zeros((n-1,10,6));res=np.zeros((n-1,10))
    openarm=d.ctrl[22:29].copy()
    digit_pairs=[]
    dex=np.array([m.geom(g).name.startswith('dex_') for g in range(m.ngeom)])
    for i in range(n):
        if i:
            d.ctrl[22:29]=openarm+ease(i/75)*(arm-openarm)
            a=ref[i];b=ref[i-1];c=ref[max(i-2,0)]
            X[i-1]=np.clip(np.stack([a,(a-b)/.025,(b-c)/.025,(b-d.qpos[Q])/.055,d.qvel[V]/2.,(d.ctrl[U]-b)/.2],axis=1),-3,3)
            pred=np.zeros(10) if st is None else forward(st['p'],X[i-1:i])[0][0]*CAP
            d.ctrl[U]=np.clip(a+pred,lo,hi)
            res[i-1]=d.ctrl[U]-a
            mj.mj_step(m,d,10)
        mj.mj_fwdPosition(m,d)
        assert not d.warning.number.any() and not d.xfrc_applied.any() and not d.qfrc_applied.any()
        for pair in d.contact.geom:
            if dex[pair[0]] and dex[pair[1]]:digit_pairs.append([i,int(pair[0]),int(pair[1])])
        q[i]=d.qpos;v[i]=d.qvel;u[i]=d.ctrl;tips[i]=d.xpos[wrist];rot[i]=d.xmat[wrist]
    err=ref[1:]-q[1:,Q]
    assert np.isfinite(q).all() and np.isfinite(v).all()
    assert q[:,2].min()>.71 and np.max(abs(q[:,4:6]))<.14
    save_data=dict(qpos=q,qvel=v,ctrl=u,phase=phase,target=ref,residual=res,wrist=tips,wristmat=rot,time=np.arange(n)*.02,digit_pairs=np.asarray(digit_pairs))
    hold=(abs(ref[1:]-ref[:-1])<1.e-8)&(np.arange(n-1)[:,None]>60)
    metric=dict(rms=np.mean(err**2)**.5,mae=np.mean(abs(err)),maxabs=abs(err).max(),
        p95=np.percentile(abs(err),95),hold_rms=np.mean(err[hold]**2)**.5,
        peak_speed=abs(v[:,V]).max(),pelvis_min=q[:,2].min(),peak_rollpitch_proxy=np.max(np.linalg.norm(q[:,4:6],axis=1))*2,
        peak_res=abs(res).max(),control_steps=n-1,self_contact_samples=len(digit_pairs))
    return X,res,err,metric,save_data

def check_resume(st):
    X=np.random.default_rng(1).normal(size=(158,10,6))
    Y=np.random.default_rng(2).normal(size=(158,10))*.14
    a=load('latest')
    b=load('latest')
    assert all(np.array_equal(x,y) for g in ('p','m','v') for x,y in zip(st[g],a[g]))
    fit(a,X,Y,1);fit(b,X,Y,1)
    assert a['step']==b['step'] and all(np.array_equal(x,y) for g in ('p','m','v') for x,y in zip(a[g],b[g]))
    loss,gr=lossgrad(b['p'],X,Y)
    errors=[]
    for k,g in enumerate(gr):
        x=b['p'][k];j=np.unravel_index(abs(g).argmax(),g.shape);prev=x[j]
        x[j]=prev+1e-6;hi=lossgrad(b['p'],X,Y)[0]
        x[j]=prev-1e-6;lo=lossgrad(b['p'],X,Y)[0]
        x[j]=prev;errors.append(abs(g[j]-(hi-lo)/2.e-6))
    assert max(errors)<1e-7
    return max(errors)

def train(epochs,resume=False):
    st=load('latest') if resume else init()
    log=json.loads((D/'train.json').read_text()) if resume else []
    for round_idx in range(st['epoch'],epochs):
        t=time.perf_counter()
        x=[];y=[];rms=[]
        for i in TRAIN:
            X,R,err,m,rec=collect(target(i),st)
            # ILC feedback uses the measured achieved errors as regression targets.
            # Only completed training simulations contribute to the optimization.
            delta=np.pad(err,((0,1),(0,0)),mode='edge')
            Y=np.clip((R+.77*(.7*delta[:-1]+.3*delta[1:]))/CAP,-.95,.95)
            x.append(X);y.append(Y);rms.append(m['rms'])
            if not log and i==TRAIN[0]:print('First dynamics',m,flush=True)
        p=[w.copy() for w in st['p']]
        loss=fit(st,np.concatenate(x),np.concatenate(y))
        delta=sum(np.sum((a-b)**2) for a,b in zip(p,st['p']))**.5
        assert delta>0
        val=np.mean([collect(target(seed),st)[3]['rms'] for seed in DEV])
        st['epoch']+=1
        if val<st['best']:st['best']=float(val);save('best',st)
        save('latest',st)
        row=dict(round=st['epoch'],train_rms=np.mean(rms),dev_rms=val,loss=loss,delta_l2=delta,
             steps=st['step'],train_ctrl=st['epoch']*len(TRAIN)*410,wall_s=time.perf_counter()-t)
        log.append(row);report('train.json',log);print(row,flush=True)
    report('restore.json',dict(step=st['step'],fresh_adam_replay_equal=True,max_grad_diff=check_resume(st)))
    return st

def demo():
    st=load('best')
    a=collect(demonstration(),st)
    np.savez_compressed(D/'demo.npz',**a[-1])
    report('demo.json',dict(metrics=a[3],phase=[(j/50,str(k)) for j,k in enumerate(a[-1]['phase']) if j==0 or a[-1]['phase'][j-1]!=k],
         range_rad=np.ptp(a[-1]['qpos'][:,Q],axis=0),sha256=sha(D/'demo.npz')))
    print('Demo',a[3],flush=True)

def evaluate():
    st=load('best')
    rows=[]
    for seed in TEST:
        data=target(seed)
        rows.append(dict(seed=seed,pd=collect(data)[3],learned=collect(data,st)[3]))
    iso={}
    for label,net in [('pd',None),('learned',st)]:
        X,R,err,m,rec=collect(isolation(),net)
        q=rec['qpos'][:,Q];ref=rec['target']
        matrix=[]
        for j in range(10):
            ids=np.flatnonzero((abs(ref[:,j]-OPEN[j])>.06)&(np.arange(len(ref))>=80))
            matrix.append(np.max(abs(q[ids]-q[ids[0]-5]),axis=0))
        matrix=np.array(matrix)
        off=matrix.copy();off[np.diag_indices(10)]=0.
        iso[label]=dict(metrics=m,matrix=matrix,min_excursion=np.diag(matrix).min(),max_crosstalk_rad=off.max())
        if label=='learned':np.savez_compressed(D/'isolation.npz',**rec)
    avg={g:{k:np.mean([x[g][k] for x in rows]) for k in rows[0][g]} for g in ['pd','learned']}
    out=dict(metric=METRIC,controller='Ten independent 6x14x1 MLP residuals on position PD',seed=SEED,
        train=TRAIN,dev=DEV,test=TEST,best_epoch=st['epoch'],best_sha=sha(D/'best.npz'),rows=rows,mean=avg,
        isolation=iso,hand_sha=sha(HERE/'hand214.py'),mj=mj.__version__,numpy=np.__version__,python=sys.version)
    report('evaluation.json',out)
    print('Unseen mean',avg,flush=True)
    print('Isolated min excursion and max crosstalk',[(k,v['min_excursion'],v['max_crosstalk_rad']) for k,v in iso.items()])

def verify():
    report_data={}
    model=load('best')
    for name,fn in [('demo',demonstration),('isolation',isolation)]:
        fname=D/(name+'.npz')
        with np.load(fname,allow_pickle=False) as z:saved=dict(z)
        repeat=collect(fn(),model)[-1]
        assert all(np.array_equal(saved[k],repeat[k]) for k in saved)
        m,d,*_=world()
        names=[m.geom(j).name for j in range(m.ngeom)]
        dex=np.array([s.startswith('dex_') for s in names])
        cabinet=np.array([s.startswith('cab_') for s in names])
        palm=np.array([s=='right_palm' for s in names])
        maxq=maxv=0.
        self_hits=other_hits=cab_hits=external=0
        tipids=[m.geom('dex_'+n+'_tip').id for n in NAMES]
        axis=m.body('right_wrist_yaw_link').id
        min_distance=100.
        traj=[]
        for i,u in enumerate(saved['ctrl']):
            if i:
                d.ctrl[:]=u
                for _ in range(10):
                    mj.mj_step(m,d)
                    for a,b in d.contact.geom:
                        if dex[a] or dex[b]:
                            if (dex[a] or palm[a]) and (dex[b] or palm[b]):self_hits+=1
                            elif cabinet[a] or cabinet[b]:cab_hits+=1
                            else:other_hits+=1
                    external+=int(d.xfrc_applied.any() or d.qfrc_applied.any())
                    assert not d.warning.number.any()
            mj.mj_fwdPosition(m,d)
            tips=(d.geom_xpos[tipids]-d.xpos[axis])@d.xmat[axis].reshape(3,3)
            traj.append(tips)
            min_distance=min(min_distance,float(np.linalg.norm(tips[0]-tips[3])-m.geom_size[tipids[0],0]-m.geom_size[tipids[3],0]))
            maxq=max(maxq,float(abs(d.qpos-saved['qpos'][i]).max()))
            maxv=max(maxv,float(abs(d.qvel-saved['qvel'][i]).max()))
        assert maxq<1e-10 and maxv<1e-10 and not external and not self_hits and not cab_hits and not other_hits
        dur=float(saved['time'][-1])
        assert abs(d.time-dur)<1.e-8
        tips=np.asarray(traj)
        report_data[name]=dict(source=sha(fname),duration_s=dur,ctrl_ticks=len(traj)-1,physics_ticks=(len(traj)-1)*10,
            weights_sha=sha(D/'best.npz'),policy_replay_exact=True,max_q_err=maxq,max_v_err=maxv,
            finger_self_contact_pairs=self_hits,other_finger_contacts=other_hits,cabinet_finger_contacts=cab_hits,
            external_force_samples=external,min_thumb_ring_clearance_observed_m=min_distance,
            peak_fingertip_excursion_m=np.max(np.linalg.norm(tips[80:]-tips[80],axis=2),axis=0))
    print(report_data)
    report('replay.json',report_data)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cmd',choices=['train','resume','demo','eval','smoke','verify']);p.add_argument('--rounds',type=int,default=6)
    args=p.parse_args()
    if args.cmd in ('train','resume'):train(args.rounds,args.cmd=='resume')
    elif args.cmd=='demo':demo()
    elif args.cmd=='eval':evaluate()
    elif args.cmd=='verify':verify()
    else:
        m,d,*_=world()
        print(m.nu,d.qpos[Q],m.actuator_ctrlrange[U])
        for ref in [demonstration(),isolation(),target(TRAIN[0])]:
            X,R,e,metrics,r=collect(ref)
            print(metrics,r['wrist'][-1],r['wristmat'][-1])
