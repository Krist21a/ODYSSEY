"""Learn nominal COM and velocity relative to the integrated command and stance foot."""
from core113 import *
def sample(i):
    seed=8783000+i;rng=np.random.default_rng(seed+660)
    v,w=float(rng.uniform(.162,.272)),(rng.choice([-1.,1.])*rng.uniform(.122,.254) if i%3 else 0.)
    s=motion(seed,[(129,v,w),(94,v*.94,-.73*w)]+([(76,0.,0.),(113,.219,0.)] if i%4==1 else []),mu=float(rng.uniform(.41,.80)),start=26,stop=90)
    if i%2:s['cues']=[[27,100,int(rng.integers(1,8))],[100,174,int(rng.integers(1,8))],[174,259,int(rng.integers(1,8))]]
    r,_=episode('p112',s)
    v0=w0=idle=0.;A=[];B=[]
    m,d,_=arena()
    for k in range(r.n):
        v,w=r.cmd[k]
        v0+=.13*(v-v0);w0+=.13*(w-w0)
        idle=min(1.,idle+.05) if abs(v)+abs(w)<.001 else 0.
        d.qpos[:]=r.q[k];d.qvel[:]=r.u[k]
        mj.mj_kinematics(m,d);mj.mj_comPos(m,d);mj.mj_comVel(m,d);mj.mj_subtreeVel(m,d)
        O=rot(r.q[k]);com=d.subtree_com[1,:2]
        A.append(feature(r.phase[k],v,w,v0,w0,idle))
        B.append(np.vstack([com-r.ref[k,:2],d.subtree_linvel[1,:2],com-r.ft[k,0,:2],com-r.ft[k,1,:2]])@O)
    return np.array(A),np.array(B).reshape(-1,8),r.n,r.fall
def main(workers):
    previous_seal()
    with ProcessPoolExecutor(workers) as pool:arr=list(pool.map(sample,range(56)))
    def data(a):return [np.vstack([r[k] for r in a if not r[3]]) for k in (0,1)]
    x,y=data(arr[:44]);t,b=data(arr[44:])
    wt=np.ones(len(y))
    for i in range(6):
        xp=x.T*wt
        p=np.linalg.solve(xp@x+np.eye(x.shape[1])*2.,xp@y)
        wt=np.clip(.042/(1.e-6+np.linalg.norm(x@p-y,axis=1)),.10,1.)
    np.savez(T13/'reference.npz',coef=p)
    score=dict(first_seed=8783000,n=56,train=len(x),valid=len(t),total=sum(r[2] for r in arr),falls=sum(r[3] for r in arr),
           rmse=np.mean((t@p-b)**2,axis=0)**.5,zero=np.mean(b**2,axis=0)**.5,sha=digest(T13/'reference.npz'))
    save(T13/'reference.json',score);print(encode(score))
if __name__=='__main__':main(int(sys.argv[1]))
