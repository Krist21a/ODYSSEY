"""Learned servo references plus a load-gated probe, opposing thumb regulation and release."""
from optim import *
RUN=HERE/'run'
BASEP=np.load(RUN/'train_best.npz')['p']
class Sensor:
    def __init__(self,p):
        self.p=p;self.first=None;self.delta=np.zeros(10);self.lag=0.;self.thumb=0.;self.trace=[];self.begin()
    def begin(self): self.fn=np.zeros(5);self.peak=0.
    def touch(self,fn):
        self.fn+=.1*fn;self.peak=max(self.peak,sum(fn))
    def adjust(self,i,cmd,u):
        if i<990 or i>1220:return cmd
        if self.first is None and self.peak>.10:self.first=i
        if self.first is None:return cmd
        j=i-self.first
        # Slow down for the first 140 ms of measured load. No object angle used.
        rate=.24 if j<7 else (1.16 if j>66 and self.lag>.01 else 1.)
        self.lag=max(0.,self.lag+1.-rate)
        t=i-self.lag
        if t<i:
            k=int(t);cmd=u[k]+(t-k)*(u[k+1]-u[k])
        # Close bottom finger when unloading and yield to excessive normal force.
        target,forcegain,advance,tuck,p2,p3,p4=self.p
        g=ease((j-2)/10)*ease((j-60)/-12)
        self.thumb+=.32*(np.clip(forcegain*(target-self.fn[0]),-.046,.065)-self.thumb)
        cmd=cmd.copy()
        cmd[29]+=g*(self.thumb+advance*ease((j-11)/18))
        cmd[30]+=g*tuck
        cmd[31]+=g*p2
        cmd[33]+=g*p3
        cmd[35]+=g*p4
        self.trace.append([i*.02,self.lag,g*self.thumb,*self.fn])
        return cmd
def evaluate(x):
    p=x[:13];law=Sensor(x[13:])
    a=ready().clone().play(ctrl(p),first=961,last=1170,law=law)
    r=a.report();r.pop('events');r['first']=law.first
    return r
def grade(r):
    h,l,arc=r['hold'],r['pair'],r['arc']
    return 4*r['pwr']+min(arc,.36)*27+min(l,420)/100+min(h,660)/300-.42*max(0,r['f']-3)-.045*r['f']-1.5*r['side']-6*max(0,r['imp']-2.15)-.39*r['imp']
P=np.r_[BASEP,.8,.023,.033,-.02,0.,.015,.016]
STD=np.r_[std*.14,.29,.012,.028,.038,.033,.034,.028]
LO=np.r_[lower,.25,.002,-.035,-.10,-.08,-.055,-.056]
HI=np.r_[upper,1.5,.055,.105,.12,.10,.12,.13]
def train(n=10,pop=30,resume=False):
    start=time.time();rng=np.random.default_rng(21427);center=P.copy();sigma=STD.copy();hist=[];i0=0;best=-np.inf
    if resume:
        z=np.load(RUN/'adaptive.npz');center=z['center'];sigma=z['sigma'];i0=int(z['epoch']);best=float(z['best']);rng.bit_generator.state=json.loads(str(z['random']));hist=json.loads((RUN/'adaptive.json').read_text())[:pop*i0]
    with ProcessPoolExecutor(6) as ex:
        for gen in range(i0,n):
            batch=np.clip(center+rng.normal(size=(pop,len(center)))*sigma,LO,HI);batch[0]=center
            result=list(ex.map(evaluate,batch));scores=np.array([grade(r) for r in result]);ix=np.argsort(-scores);elite=batch[ix[:max(5,pop//5)]]
            center=.3*center+.7*elite.mean(0);sigma=np.maximum(STD*.15,.35*sigma+.65*elite.std(0))
            hist.extend([dict(generation=gen,p=p.tolist(),score=float(sc),r=r) for p,r,sc in zip(batch,result,scores)])
            if scores[ix[0]]>best:
                best=scores[ix[0]];np.savez(RUN/'adaptive_best.npz',p=batch[ix[0]],score=best,epoch=gen+1)
            (RUN/'adaptive.json').write_text(json.dumps(hist))
            np.savez(RUN/'adaptive.npz',epoch=gen+1,center=center,sigma=sigma,random=json.dumps(rng.bit_generator.state),best=best)
            print(gen+1,round(time.time()-start,1),round(best,3),result[ix[0]],flush=True)
if __name__=='__main__':train(int(sys.argv[1]),resume='--resume' in sys.argv)
