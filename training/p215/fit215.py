from motion215 import *
import time
from concurrent.futures import ProcessPoolExecutor
C=math.atan(.015/.056)
U=np.load(RUN/'targets.npy')
REF=dict(np.load(RUN/'reach.npz'))
start=982;end=1200;length=end-start+1
ix=np.arange(start,end+1)
OPEN=np.array([1.29,.039,.155,.155,.155,.155])
Q=np.array([1.29,.093878,.351839,.358625,.355076,.338267])
def generate():
    ik=IK();a0=[];inv=[];refs=[];angles=[];errs=[]
    for i in ix:
        q=REF['qpos'][i].copy()
        angle=.466*blend(1066,1106,i)
        x,r=grip(angle,np.array([-.195,-.061,-.020]))
        x-=rot(1,angle)[:,0]*(.077*blend(1043,997,i)+.098*blend(1099,1142,i))
        a,J,e=ik.solve(q,x,r,8)
        a0.append(a);inv.append(J);refs.append(x);angles.append(angle);errs.append(e)
    print('fit mm',np.round(np.array(errs)[::10]*1000,2))
    np.savez(RUN/'map.npz',a=a0,J=inv,x=refs,theta=angles)
if __name__=='__main__' and 'build' in sys.argv:generate()
M=dict(np.load(RUN/'map.npz'))
init=np.array([.002,.002,.000,.0, .001,.001,.0, .007,.004,.004,.004,.004, .000,.000,.000,.000,0])
sigma=np.array([.003,.002,.002,.022,.004,.004,.025,.008,.013,.013,.013,.013,.009,.008,.018,.006,.008])
def command(p):
    u=U.copy()
    dx,dz,dy,pitch,dx1,dz1,pit1,thumb,j1,j2,j3,j4,extra,curl,roll,lift,push=p
    a=M['theta']/.466
    w=blend(982,1015,ix)*blend(1194,1148,ix)
    l=blend(998,1045,ix)*blend(1157,1118,ix)
    rel=blend(1097,1116,ix)
    dp=np.zeros((length,6))
    dp[:,0]=dx+a*dx1+push*rel;dp[:,2]=dz+a*dz1+lift*rel;dp[:,1]=dy
    dp[:,4]=.136*(pitch+a*pit1);dp[:,3]=.136*roll
    b=M['a']+np.einsum('ijk,ik->ij',M['J'],dp)
    # Limited command lead for the wrist motion.
    b+=np.gradient(b,axis=0)*.47
    u[ix,22:29]+=w[:,None]*(b-u[ix,22:29])
    closed=Q+np.r_[0.,thumb,j1,j2,j3,j4]
    v=blend(1031,1060,ix)*blend(1138,1105,ix)
    shaped=OPEN+v[:,None]*(closed-OPEN)+a[:,None]*v[:,None]*np.r_[0.,extra,curl,curl,curl,curl]
    u[ix,29:]+=w[:,None]*(shaped-u[ix,29:])
    return u
class Record(Trial):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.obs=[]
    def clone(self):
        b=super().clone();b.obs=[];return b
    def measure(self):
        d=self.d;m=self.m;a=self.a
        grip=np.zeros(5);pads=[];pairs=0
        for j,ct in enumerate(d.contact):
            g,b=ct.geom;sign=1
            if b in self.arm:g,b=b,g;sign=-1
            if g not in self.arm:continue
            if b in self.other:
                mj.mj_contactForce(m,d,j,self.force)
                if self.force[0]>self.peak:self.peak=self.force[0];self.hit=self.names[g]+'_'+self.names[b]+'_'+str(round(d.time,3))
            if b==self.lever and g in self.kinds:
                mj.mj_contactForce(m,d,j,self.force);v=self.force[0];k=self.kinds[g];grip[k]+=v
                if v>.065:pads.append((k,ct.pos,sign*ct.frame[:3]))
        for k,x,n in pads:
            if k:continue
            for t,y,nn in pads:
                if not t or n@nn>-.8:continue
                h=y-x
                if min(n@h,-nn@h)>.65*np.linalg.norm(h):pairs|=1<<(t-1)
        if 19.6<d.time<24.05:self.obs.append((d.time,a.lever,pairs,*grip))
        return grip
@lru_cache(None)
def ready():
    return Record().walk().play(U,last=start-1)
def summary(z):
    r=z.report();del r['events']
    g=np.array(z.obs);t,y,p=g[:,:3].T;mask=(p.astype(int)[:,None]&np.array([1,2,4,8]))>0
    ns=(g[:,3:]>.065).sum(1)
    def test(b):
        h=np.flatnonzero(y>=b)
        if not len(h):return (0,0,0)
        i=h[0];best=(0,0,0)
        for j in range(4):
            if not mask[i,j]:continue
            L=i-(np.flatnonzero(~mask[:i,j])[-1] if not mask[:i,j].all() else -1)
            R=next(iter(np.flatnonzero(~mask[i:,j])),len(t)-i)
            best=max(best,(min(L,R),L,R))
        return tuple(int(a)*2 for a in best)
    v=np.any(mask,axis=1)
    a,b=test(C),test(.414)
    return dict(r,center=a,through=b,opposed=int(v.sum())*2,travel=float(np.sum(np.maximum(0,np.diff(y))*v[1:])),near=int(np.sum(v&(abs(y-C)<.09)))*2,peak=float(y.max()),five=int(np.sum(ns==5))*2,four=int(np.sum(ns>=4))*2,digits=np.round(g[:,3:].max(0),3).tolist(),at=float(t[np.argmax(y>=C)]) if y.max()>=C else None)
def evaluate(p):
    z=ready().clone().play(command(p),first=start,last=1180)
    return summary(z)
if __name__=='__main__':
    z=Record(export=True).walk().play(command(init))
    print(summary(z));z.store(RUN/'pilot.npz')
    g=np.array(z.obs)
    print(np.round(g[380:1560:50],3))
