"""Phase-aligned CMU FK, finite-foot rolling and constrained G1 IK. Kinematics only."""
from pathlib import Path
import sys,os,json,hashlib
for var in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[var]='1'
O=Path(__file__).resolve().parent
T=O.parents[1];sys.path.insert(0,str(T))
import numpy as np
import mujoco as mj
from p18.rawhuman.extract import read_clip, smooth, rot
N=512
ph=np.arange(N)/N
period=1.12
speed=.45
stride=period*speed
xml=T.parent/'ASTERIA/assets/unitree_g1/g1.xml'
def unit(v):return v/np.maximum(1.e-10,np.linalg.norm(v,axis=-1,keepdims=True))
def norm(v):return np.linalg.norm(v,axis=-1)
def samp(x,t):
    i=t.astype(int);a=(t-i).reshape((-1,)+(1,)*(x.ndim-1))
    return (1-a)*x[i]+a*x[i+1]
def filt(x,n=8):
    h=np.exp(-.5*(np.fft.rfftfreq(N)*N/n)**2).reshape((-1,)+(1,)*(x.ndim-1))
    return np.fft.irfft(np.fft.rfft(x,axis=0)*h,n=N,axis=0)
def centered(x):return x-x.mean(axis=0)
def extract(name):
    a,desc=read_clip(T/'p18'/'rawhuman'/(name+'.bvh'))
    w=a['world']
    leg=float(np.median(norm(w[:,1]-w[:,2])+norm(w[:,2]-w[:,3])))
    events=[]
    for j,sign in a['extrema']:
        b=3 if sign==1 else 7
        z=smooth((1.31*w[:,b]-.31*w[:,b+1])[:,2],2)
        lo=max(0,j-9);strike=int(lo+z[lo:j+5].argmin())
        toe=w[:,11-b]
        vel=norm(np.stack([np.gradient(smooth(x,2))*120 for x in toe[:,:2].T],axis=1))
        off=next((k for k in range(strike+1,min(strike+36,len(vel)-3)) if min(vel[k:k+3])>.27),None)
        events.append([strike,int(sign),off])
    cycles=[]; records=[]
    for (l,s,ro),(r,t,lo),(e,u,_) in zip(events,events[1:],events[2:]):
        if [s,t,u]!=[1,-1,1] or None in [ro,lo]:continue
        idx=np.interp(ph,[0,.5,1],[l,r,e])
        dx=w[e,0]-w[l,0]
        ang=np.arctan2(dx[1],dx[0])
        M=rot(np.array([-ang*180/np.pi]),'Z')[0]
        m=samp(w,idx)@M.T
        R=M@samp(a['world_R'],idx)
        rel=m-m[:,:1]
        progress=m[:,0]-(w[l,0]@M.T)-ph[:,None]*(dx@M.T)
        duty=[.5+.5*(lo-r)/(e-r),.5+.5*(ro-l)/(r-l)]
        cycles.append((rel,centered(progress),R,duty))
        records.append(dict(frames_clean_120Hz=[l,r,e],right_off=ro,left_off=lo,duty=duty,
            period_s=(e-l)/120,speed_mps=norm(dx[:2])*120/(e-l),
            separation_over_leg=np.mean(np.abs((m[:,3,0]-m[:,7,0])[[0,N//2]]))/leg,
            contralateral_r=np.corrcoef(m[:,3,0]-m[:,7,0],m[:,16,0]-m[:,13,0])[0,1]))
    return cycles,dict(id=name,source=desc['source'],sha256=desc['raw_sha256'],leg_m=leg,events=events,cycles=records)
def ease(x):
    x=np.clip(x,0,1)
    return x**3*(10+x*(-15+6*x))
def data():
    clips=[extract(n) for n in ['07_04','07_05']]
    cycles=sum([c for c,_ in clips],[])
    report=[desc for _,desc in clips]
    rel,progress,R,duties=[np.mean(a,axis=0) for a in zip(*cycles)]
    return filt(rel),filt(progress),filt(R),float(np.round(np.mean(duties)*N)/N),report


def axis(a,k):return rot(a*180/np.pi,k)
def target(m,d):
    rel,progress,R,duty,records=data()
    leg=norm(d.xpos[2]-d.xpos[5])+norm(d.xpos[5]-d.xpos[7])
    scale=leg/records[0]['leg_m']
    root=np.zeros((N,7))
    root[:,:3]=progress*scale*[.46,.87,.65]+np.column_stack([ph*stride,np.zeros(N),np.full(N,.763)])
    yaw=-centered(np.arctan2(*(rel[:,1]-rel[:,5])[:,[0,1]].T))*.68
    roll=centered(np.arctan2(R[:,0,2,1],R[:,0,2,2]))*.52
    pitch=-centered(np.arcsin(R[:,0,2,0]))*.49+.035
    rootR=axis(yaw,'Z')@axis(pitch,'Y')@axis(roll,'X')
    for i in range(N):mj.mju_mat2Quat(root[i,3:],rootR[i].ravel())
    chest=unit(rel[:,11]-rel[:,14])
    waist=np.column_stack([-.80*centered(np.arctan2(chest[:,0],chest[:,1]))-yaw,.63*centered(np.arcsin(chest[:,2]))-roll,.70*centered(np.arctan2(rel[:,9,0],rel[:,9,2]))-pitch+.052])
    ankles=[];pitches=[];contacts=[];arms=[];hands=[]
    for s in [0,1]:
        b=3+4*s;sign=1-2*s
        h=rel[:,b+1]-rel[:,b]
        p=(ph-.5*s)%1; stance=p<duty; contacts.append(stance)
        raw=-np.arctan2(h[:,2],h[:,0])
        raw-=np.mean(raw[(p>.14)&(p<.37)])
        amp=np.clip(-raw[p==0][0]*.37,.075,.16)
        kick=np.clip(raw[p==duty][0]*.30,.20,.32)
        angle=-amp*(1-ease(p/.088))+kick*ease((p-.435)/(duty-.435))
        f=np.clip((p-duty)/(1-duty),0,1)
        angle+=(np.clip(raw*.34,-.22,.37)-(kick*(1-ease(f))-amp*ease(f)))*.52*np.sin(np.pi*f)**2-(kick+amp)*ease(f)
        pitches.append(angle)
        point=np.where(angle<0,-.05,.12)
        x=(ph-p)*stride+.126
        forward=rel[:,b,0]+progress[:,0]+p*np.mean([r['speed_mps']*r['period_s'] for src in records for r in src['cycles']])
        g=forward[p==duty][0];g1=forward[p==0][0]+np.mean([r['speed_mps']*r['period_s'] for src in records for r in src['cycles']])
        rate=np.clip((forward-g)/(g1-g),0,1)
        advance=ease(f)+.7*(rate-ease(f))*np.sin(np.pi*f)**2
        x+=stride*advance+.005*angle+point*(1-np.cos(angle))+.03*np.sin(angle)
        y=sign*.086+.36*scale*centered(rel[:,b,1]+progress[:,1])*np.sin(np.pi*f)**2
        zraw=rel[:,b,2]+progress[:,2]
        arch=zraw-zraw[p==duty][0]*(1-f)-zraw[p==0][0]*f
        lift=.046*(.74+.26*np.clip(arch/.04,-.85,1))*np.sin(np.pi*f)**2
        z=.005+.03*np.cos(angle)+point*np.sin(angle)+lift
        ankles.append(np.column_stack([x,y,z]))
        sh=11+s*3;el=sh+1;wr=sh+2
        upper=unit(rel[:,el]-rel[:,sh]);lower=unit(rel[:,wr]-rel[:,el])
        upper=unit(upper*[.85,.6,1]+[0,.20*sign,0])
        lower=unit(lower*[.78,.53,1]+[.035,.046*sign,0])
        arms.append([upper*norm(d.xpos[20]-d.xpos[18]),lower*norm(d.xpos[23]-d.xpos[20])])
        X=unit(.56*lower+.44*R[:,wr,:,1]*sign)
        Z=unit(np.cross(X,unit(R[:,wr,:,2]*sign+[0,.85,0])))
        hands.append(np.stack([X,np.cross(Z,X),Z],axis=-1))
    return dict(root=root,waist=waist,ankles=np.stack(ankles,1),pitches=np.stack(pitches,1),contact=np.stack(contacts,1),arm=np.transpose(arms,(2,0,1,3)),hand=np.stack(hands,1),duty=duty,records=records,leg=leg,scale=scale)
def orient(R,A):
    B=A@R.T
    return .5*np.array([B[2,1]-B[1,2],B[0,2]-B[2,0],B[1,0]-B[0,1]])
def solve(m,d,t):
    q=np.tile(d.qpos[7:],(N,1));prior=q[0].copy()
    q[:,12:15]=t['waist']
    q[0,:12]=[-.36,0,0,.70,-.34,0]*2
    p,r=np.empty((2,3,m.nv))
    def jac(b,s):
        mj.mj_jacBody(m,d,p,r,b)
        return p[:,s].copy(),r[:,s].copy()
    lim=m.jnt_range[1:];F=axis(t['pitches'].ravel(),'Y').reshape(N,2,3,3)
    for i in range(N):
        if i:q[i,:12]=q[i-1,:12];q[i,15:]=q[i-1,15:]
        d.qpos[:7]=t['root'][i]
        for it in range(14 if i==0 else 5):
            d.qpos[7:]=q[i];mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
            for s in [0,1]:
                b=7+6*s;j=slice(s*6,s*6+6)
                J,W=jac(b,slice(s*6+6,s*6+12))
                e=t['ankles'][i,s]-d.xpos[b]
                u=orient(d.xmat[b].reshape(3,3),F[i,s])
                delta=np.linalg.solve(J.T@J+.08*W.T@W+1e-7*np.eye(6),J.T@e+.08*W.T@u)
                q[i,j]+=np.clip(delta,-.22,.22)
                b=18+s*7;k=15+s*7; j=slice(k,k+7);col=slice(k+6,k+13)
                js,_=jac(b,col);je,_=jac(b+2,col);jw,W=jac(b+5,col)
                J=np.vstack([je-js,jw-je,.053*W])
                e=np.r_[t['arm'][i,s,0]-(d.xpos[b+2]-d.xpos[b]),t['arm'][i,s,1]-(d.xpos[b+5]-d.xpos[b+2]),.053*orient(d.xmat[b+5].reshape(3,3),t['hand'][i,s])]
                delta=np.linalg.solve(J.T@J+.00027*np.eye(7),J.T@e+.00027*(prior[j]-q[i,j]))
                q[i,j]+=np.clip(delta,-.18,.18)
            q[i]=np.clip(q[i],lim[:,0]+.002,lim[:,1]-.002)
    q[:,15:]=filt(q[:,15:],10)
    return q


def build():
    m=mj.MjModel.from_xml_path(os.path.relpath(xml))
    d=mj.MjData(m);mj.mj_resetDataKeyframe(m,d,0);mj.mj_forward(m,d)
    assert m.nu==29 and np.array_equal(m.actuator_trnid[:,0],np.arange(1,30))
    t=target(m,d);q=solve(m,d,t)
    geoms=np.stack([np.where((m.geom_bodyid==b)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE))[0] for b in [7,13]])
    assert geoms.shape==(2,4) and np.allclose(m.geom_size[geoms,0],.005)
    X=[];com=[];feet=[];ncol=[]
    for i in range(N):
        d.qpos[:7]=t['root'][i];d.qpos[7:]=q[i]
        mj.mj_forward(m,d)
        X.append(d.xpos.copy());com.append(d.subtree_com[1].copy());feet.append(d.geom_xpos[geoms].copy())
        ncol.append(sum(0 not in m.geom_bodyid[c.geom] for c in d.contact))
    X=np.array(X);feet=np.array(feet);com=np.array(com)
    ankle=X[:,[7,13]];wrist=X[:,[23,30]];contact=t['contact']
    clear=feet[...,2].min(-1)-.005
    soft=sum(np.roll(contact.astype(float),i,axis=0) for i in range(-8,9))/17
    dp=np.roll(q,-1,axis=0)-q
    vel=(np.roll(q,-1,axis=0)-np.roll(q,1,axis=0))*N/(2*period)
    blob=dict(q=q,dq=vel,joint_names=np.array([m.joint(i).name for i in range(1,30)]),period=period,speed=speed,period_s=period,speed_mps=speed,phase=ph,contact=contact.astype('uint8'),contact_soft=soft,ankle=ankle,feet=feet,com=com,wrist=wrist,root=t['root'],clearance=clear,leg_m=t['leg'],duty=t['duty'],pitch=t['pitches'],xpos=X,step_m=stride/2,source=np.array([c['id'] for c in t['records']]),scale=t['scale'])
    D=np.roll(feet,-1,axis=0)-feet;D[-1,...,0]+=stride
    D[...,0]-=.005*(np.roll(t['pitches'],-1,axis=0)-t['pitches'])[:,:,None]
    mask=(feet[...,2]<.0051)&(np.roll(feet[...,2],-1,axis=0)<.0051)&contact[...,None]&np.roll(contact,-1,axis=0)[...,None]
    slip=(norm(D[...,:2])*mask).sum(-1)/np.maximum(1,mask.sum(-1))
    report=dict(raw=t['records'],model_sha256=hashlib.sha256(xml.read_bytes()).hexdigest(),g1_leg_m=t['leg'],scale=t['scale'],duty=t['duty'],max_ankle_residual_mm=norm(ankle-t['ankles']).max()*1000,max_seam_rad=np.abs(dp[-1]).max(),max_step_rad=np.abs(dp).max(),max_speed_rad_s=np.abs(vel).max(),min_limit_margin_rad=np.minimum(q-m.jnt_range[1:,0],m.jnt_range[1:,1]-q).min(),max_contact_err_mm=np.abs(clear[contact]).max()*1000,min_gap_mm=clear.min()*1000,apex_mm=(clear.max(0)*1000).tolist(),stance_slip_mm_per_m=slip.sum()*1000/stride,self_contact_frames=int(np.sum(np.array(ncol)>0)),contra_r=np.corrcoef(ankle[:,0,0]-ankle[:,1,0],wrist[:,1,0]-wrist[:,0,0])[0,1])
    print({k:v for k,v in report.items() if k!='raw'})
    print(np.column_stack((q.min(0),q.max(0),np.abs(vel).max(0))).round(3))
    np.savez_compressed(O/'gait.npz',**blob)
    report['holdout']=extract('08_04')[1]
    (O/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__':build()
