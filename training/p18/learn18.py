"""Fit a cyclic bilateral walk, motion primitives and a static balance predictor."""
from space18 import *
SRC=HERE/'source/g1moves'
# Human takes. Frame bounds inclusive and zero based. The last value sets playback seconds.
WINDOWS=[
 ('B_HandsUp',56,120,1.06),('B_HandsUp',134,184,.92),
 ('B_ForwardKarate',411,455,1.02),('B_ForwardKarate',535,619,1.24),
 ('B_StretchDance',391,480,1.46),('B_BowKarate',680,713,.94),('B_HandsChop',339,401,1.07)]
def design(t):
    h=(t[:,None]-np.linspace(0.,1.,15)[None,:])/.073
    a=np.exp(-.5*h*h)
    return a/a.sum(1)[:,None]
def periodic(p):
    a=p[:,None]*np.arange(1,6)[None,:]
    return np.column_stack((np.ones(len(a)),np.sin(a),np.cos(a)))
def ridge(x,y,l):
    return np.linalg.solve(x.T@x+l*np.eye(x.shape[1]),x.T@y)
def human(name):
    z=np.load(HERE/'rawhuman'/(name+'.npz'))
    x=z['local'];ext=z['extrema'];n=len(x)
    def pitch(a,b):
        u=x[:,b]-x[:,a]
        return -np.arctan2(u[:,0],-u[:,2])
    def flex(a,b,c):
        u=x[:,b]-x[:,a];v=x[:,c]-x[:,b]
        return np.arccos(np.clip((u*v).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)),-1,1))
    shoulder=x[:,11]-x[:,14]
    out=np.zeros((n,29))
    for a,b,i,j in [(1,11,0,15),(5,14,6,22)]:
        out[:,i]=pitch(a,a+1)
        out[:,i+3]=flex(a,a+1,a+2)
        out[:,i+4]=-out[:,i]-out[:,i+3]
        out[:,j]=pitch(b,b+1)
        out[:,j+3]=np.pi/2.-flex(b,b+1,b+2)
    out[:,12]=-np.arctan2(shoulder[:,0],shoulder[:,1])
    out[:,13]=np.arctan2(shoulder[:,2],shoulder[:,1])
    out[:,14]=np.arctan2(x[:,9,0],x[:,9,2])
    return out,ext
def cycle(name):
    x,ext=human(name)
    keep=ext[ext[:,1]==1,0]
    initial,final=keep[0],keep[-1]
    events=ext[(ext[:,0]>=initial)&(ext[:,0]<=final)]
    assert (np.diff(events[:,1])!=0).all()
    # Left ankle leads at +pi/2, right at +3pi/2. Align every half stride.
    p=np.interp(np.arange(initial,final),events[:,0],np.arange(len(events))*np.pi+np.pi/2)
    q=x[initial:final].copy()
    q-=q.mean(0)
    return p,q
def learn_walk():
    a,b=[cycle(n) for n in ('07_04','07_05')]
    p=np.r_[a[0],b[0]];q=np.vstack([a[1],b[1]])
    mirror=q.copy()
    for i,j,k in ((0,6,6),(15,22,7)):
        mirror[:,i:i+k],mirror[:,j:j+k]=q[:,j:j+k],q[:,i:i+k]
    mirror[:,12:14]*=-1.
    pars=ridge(periodic(np.r_[p,p+np.pi]),np.vstack([q,mirror]),.15)
    pp,qq=cycle('08_04')
    pred=periodic(pp)@pars
    ix=[0,3,6,9,12,13,14,15,18,22,25]
    valid=np.sqrt(np.mean((pred[:,ix]-qq[:,ix])**2,axis=0))
    grid=periodic(np.linspace(0,2*np.pi,512,endpoint=False))@pars
    # Map amplitude, not human stride length, to the smaller G1.
    amp=np.array([.127,0,0,.154,.117,0]*2+[.058,.024,.021]+[.151,0,0,.084,0,0,0]*2)
    field=grid*amp/np.maximum(.01,np.max(np.abs(grid),axis=0))
    # Estimate shoulder vs pelvis yaw lead per turn from two additional performances.
    lead=[]
    for name in ['16_27','16_29']:
        yaw=np.unwrap(np.load(HERE/'rawhuman'/(name+'.npz'))['yaw'])
        posture=human(name)[0][:,12]
        rate=np.gradient(yaw)*120.
        lead.append(float(np.clip(np.dot(posture-posture[:15].mean(),rate)/np.dot(rate,rate),-.32,.32)))
    return field,pars,dict(train=['07_04','07_05'],cycles_fit=4,frames_fit=len(p),holdout='08_04',
        frames_holdout=len(pp),columns=ix,holdout_rmse_deg=np.rad2deg(valid).tolist(),
        holdout_mean_rmse_deg=float(np.rad2deg(valid).mean()),turn_yaw_lead_s=lead)
def adjust(q,k):
    # No pelvis translation or human foot placement is sent to G1. Preserve fine fingerless wrist cues.
    x=q[:,12:]-STAND[12:]
    x[:,1]-=.09
    x*=np.array([.53,.38,.43]+[.68,.75,.63,.77,.76,.76,.76]*2)
    if k==1:x[:,3:10]*=.39
    if k==2:x[:,10:]*=.17
    limit=np.array([.27,.118,.18]+[1.37,1.17,1.07,1.36,.80,.75,.74]*2)
    return np.clip(x,-limit,limit)
def static_balance(e,X):
    d=mj.MjData(e.model)
    d.qpos[:]=e.data.qpos
    d.qpos[:7]=[0,0,.8,1,0,0,0]
    d.qpos[7:]=STAND
    def measure(x):
        d.qpos[19:]=STAND[12:]+x
        mj.mj_kinematics(e.model,d);mj.mj_comPos(e.model,d)
        return d.subtree_com[1,:2].copy()
    zero=measure(0.)
    y=np.array([measure(x)-zero for x in X])
    features=np.column_stack([np.sin(X),np.cos(X)-1])
    weights=ridge(features,y,.013)
    return weights,float(np.sqrt(np.mean((features@weights-y)**2))*1000)
def fit():
    e=environment('flat');assert np.array_equal(e.stand,STAND)
    for f in load(SRC/'sources.json')['files']:assert digest(SRC/f['file'])==f['sha256']
    field,pars,walk=learn_walk()
    W=[];data=[];info=[];curves=[np.zeros((101,17))];truth=[curves[0]]
    for k,(take,a,b,seconds) in enumerate(WINDOWS,1):
        q=np.loadtxt(SRC/(take+'.csv'),delimiter=',')[a:b+1,7:]
        adj=adjust(q,k);t=np.linspace(0.,1.,len(q))
        fit=np.arange(len(q))%5!=2
        H=design(t)
        w=ridge(H[fit],adj[fit],.0018)
        W.append(w);data.append(adj[fit])
        grid=np.minimum(np.arange(101)*DT/seconds,1.)
        curves.append(design(grid)@w)
        # Evaluation signal comes from source frames directly, never from the fitted weights.
        truth.append(np.column_stack([np.interp(grid,t,y) for y in adj.T]))
        err=H[~fit]@w-adj[~fit]
        info.append(dict(id=k,name=CUES[k],take=take,window=[a,b],seconds=seconds,fit=int(fit.sum()),
                test=int((~fit).sum()),test_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(err**2))))))
    bal,mm=static_balance(e,np.vstack(data))
    out=RUN/'fit';out.mkdir(parents=True,exist_ok=True)
    meta=dict(walk=walk,actions=info,com_train_rmse_mm=mm,train_frames=sum(k['fit'] for k in info),test_frames=sum(k['test'] for k in info),
        raw_hashes={str(p.relative_to(HERE)):digest(p) for p in sorted((HERE/'rawhuman').glob('*.npz'))},
        human_revision=load(SRC/'sources.json')['revision'])
    np.savez(out/'human.npz',gait=field,fourier=pars,primitives=W,decoded=curves,reference=truth,com=bal,
             turn_lead=np.mean(walk['turn_yaw_lead_s']))
    save(out/'fit.json',meta);print(meta['walk'],meta['train_frames'],meta['test_frames'],mm)
    for f in info:print(f['name'],round(f['test_rmse_deg'],3))
if __name__=='__main__':fit()
