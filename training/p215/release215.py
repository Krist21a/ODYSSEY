from record215 import *
p=np.array(json.loads((RUN/'take.json').read_text())['parameters'])
anchor=command(p)
def soften(v):
    dx,dz,phi,tilt,lo,hi,op=v
    u=anchor.copy();w=blend(1101,lo,ix)*blend(hi,lo+6,ix)
    dp=np.zeros((length,6));dp[:,0]=dx;dp[:,2]=dz;dp[:,4]=.136*phi;dp[:,3]=.136*tilt
    u[ix,22:29]+=np.einsum('ijk,ik->ij',M['J'],dp)*w[:,None]
    u[ix,31:]+=op*w[:,None]
    return u
class Probe(Record):
    def measure(self):
        f=super().measure()
        if self.d.time>22.012:self.active.append((self.d.time,max(abs(self.d.qvel[35:47])),self.a.fl,self.a.lever,self.d.qpos[2]))
        return f
@lru_cache(None)
def start_pose():
    z=Probe().walk();z.active=[];return z.play(anchor,last=1101)
def sim(v):
    z=start_pose().clone();z.active=[];z.play(soften(v),first=1102,last=1184);tr=np.array(z.active);t,vel,fl,y,h=tr.T
    r=summary(z);r.pop('hold');r.pop('pair');r.pop('arc')
    quiet=np.flatnonzero((fl<.065)&(t>=22.026));quit_at=quiet[0] if len(quiet) else len(t)-1
    returns=int(sum(fl[quit_at:]>.065))
    quality=-int(not z.a.power)*40-z.peak-35*max(0,vel.max()-.486)-returns*.45-3*fl[quit_at:].max()-4*max(0,z.a.imp_l-2.43)-np.linalg.norm(np.array(v)[:4]*[50,50,6,6])-abs(v[-1])-vel.max()*.8-4*(t[quit_at]-22.026)
    return dict(v=v.tolist(),score=float(quality),release=t[quit_at],r=returns,vel=vel.max(),rebound=fl[quit_at:].max(),imp=z.a.imp_l,peak=z.a.peak_l,pwr=z.a.power,angle=z.a.lever,other=float(z.peak),minz=h.min())
if __name__=='__main__':
    rng=np.random.default_rng(21588)
    vs=rng.uniform([-.009,-.003,-.085,-.05,1109,1138,-.107],[.003,.012,.019,.037,1117,1163,-.02],(128,7))
    vs[0]=[0,0,0,0,1112,1155,0]
    out=[]
    with ProcessPoolExecutor(6) as pool:
        for j,row in enumerate(pool.map(sim,vs)):
            out.append(row)
            if j%16==15:
                (RUN/'release.json').write_text(json.dumps(out))
                print(j,max(out,key=lambda x:x['score']),flush=True)
