"""Detailed diagnostic traces. 100% development seeds, not used for testing."""
from rhythm_fit import *
from sim17e import rollout as evaluate,motion
def inspect_one(x):
    model,p,i,row=x
    v,w,j,a,ang=row
    s=motion(1169000+i,[(j,v,w)],pulses=[(95,a,ang)] if a else [],start=25,stop=66)
    vals=evaluate(s,model,p)
    t,c,feet,l,fall=vals.t,vals.ct,vals.ft,vals.low,vals.fall
    q,u,ctrl,ref=vals.q,vals.u,vals.ctrl,vals.ref
    end=len(t)-1
    error=t[:,[0,1,3]]-ref[:len(t)]
    def seg(k):
        t0=t[k];theta=t0[3];xx=math.cos(theta);yy=math.sin(theta)
        return [k*.02,*[round(x,3) for x in (t0[5]*xx+t0[6]*yy,-t0[5]*yy+t0[6]*xx,
             error[k,0]*xx+error[k,1]*yy,-error[k,0]*yy+error[k,1]*xx,error[k,2],t0[4],t0[2])]]
    idx=slice(45,min(end,s['b']))
    ev=np.diff(c.astype(np.int16),axis=0)[idx]
    lift=l[idx]
    data=dict(v=v,w=w,push=a,angle=ang,steps=end,fall=fall,slip=t[:,9].sum(),pos=np.linalg.norm(t[-1,:2]-ref[-1,:2]),yaw=abs(t[-1,3]-ref[-1,2]),
              ds=c[idx].all(1).mean(),peak=np.max(lift),cadence=60.*(ev==1).sum()/len(ev)/.02,vel=t[-8:,10].mean(),
              stance=bool(c[-10:].all()),angular=t[idx,8].mean(),knee=q[idx,10].mean(),torso=q[idx,19].std(),arm=q[idx,22].std(),
              jump=np.mean(np.linalg.norm(np.diff(u[idx,6:18],axis=0),axis=1)),
              samples=[seg(i) for i in [25,50,75,100,125,150,175,200,225,250,275] if i<=end]+[seg(end)])
    return data
def main():
    model=sys.argv[1]
    p=np.load(sys.argv[2]) if len(sys.argv)>2 else None
    rows=[(.19,0,210,0,0),(.19,.26,210,0,0),(.19,-.26,210,0,0),(.275,0,210,0,0),(.29,-.22,210,0,0),(.32,0,210,0,0),
          (.34,.23,210,0,0),(.395,0,210,0,0),(.38,-.26,210,0,0),(.42,.29,210,0,0),(.0,.27,210,0,0),
          (.21,0,210,6.5,0),(.21,.24,210,6.5,90),(.21,0,210,6.5,180),(.21,-.24,210,6.5,-90)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        out=list(pool.map(inspect_one,[(model,p,i,r) for i,r in enumerate(rows)]))
    dfile=STORE/(sys.argv[3] if len(sys.argv)>3 else 'diag.json')
    dfile.write_text(encode(out))
    for r in out:
        print(' '.join(str(round(r[k],3)) for k in ['v','w','push','steps','pos','yaw','ds','peak','cadence','slip','vel','jump']))
if __name__=='__main__':main()
