"""Additional locked experiment for the short-interval regression. Only observed impulse onsets."""
from freeze113 import *
from controller113 import Controller as Parent,LOW as PL,HIGH as PH
INIT=np.zeros(10)
SCALE=np.array([.50,.57,.42,.44,.56,.39,.53,.56,.35,.52])
class Controller(Parent):
    def __init__(self,p):
        super().__init__(gains(),flow=True)
        self.par13=np.clip(p,-.85,1.10)
        self.nominal13=self.servo.p.copy()
        self.default12=self.par12.copy()
        self.signal13=-1000;self.force13=0.;self.activations=[]
    def act(self,e,v=0.,w=0.,cue=0):
        o=self.tracker
        # Observe after the first sample of evidence. Do not observe planner
        # re-evaluations, contact forces, route time, or number of actual pushes.
        if o.age==1:
            if 14<=self.clock-self.signal13<=58:
                self.activations.append(self.clock);self.force13=1.
            self.signal13=self.clock
        if self.force13:
            z=self.par13*self.force13
            ps=self.nominal13.copy()
            ps[:6]*=(1.+z[:6]);ps[12]*=1.+z[6];ps[15]*=1.+z[7]
            self.servo.p=np.clip(ps,PL,PH)
            self.par12[4:6]=self.default12[4:6]*(1.+z[8])
            self.par12[6:10]=self.default12[6:10]*(1.+z[9])
            self.force13*=.972
            if self.force13<.007:
                self.force13=0.;self.servo.p=self.nominal13.copy();self.par12[:]=self.default12
        return super().act(e,v,w,cue)

def traincases(task,rng,it,count,valid=False):
    first=9473000 if valid else 9423000+it*24
    runs=[]
    for i in range(count):
        w=rng.choice([-1,1])*rng.uniform(.13,.238)
        v=rng.uniform(.17,.244)
        a=int(rng.integers(57,96));b=a+int(rng.integers(26,42));c=b+int(rng.integers(32,49))
        phi=rng.uniform(61,118)*rng.choice([-1,1])
        pushes=[[a,rng.uniform(4.2,7.65),phi],[b,rng.uniform(4.,7.7),rng.uniform(-180.,180.)],[c,rng.uniform(4.5,7.6),-phi+rng.uniform(-27,27)]]
        s=motion(first+i,[(134,v,w),(c-80,.222,0.)],pushes,rng.uniform(.418,.79),27,84)
        k=[3,1] if i%2 else [4,2]
        s['cues']=[[29,65,7],[65,145,k[0]],[145,199,k[1]],[199,s['b']+5,6]]
        runs.append(s)
    return runs
def fresh():
    for i,s in enumerate(scenarios(9573000,36)):
        s['pulses'][1][0]=s['pulses'][0][0]+28+2*(i%6)
        s['pulses'][2][0]=s['pulses'][1][0]+35+2*(i%7)
        yield s
def compare(work):
    k,s,p=work
    if k=='rapid':
        c=Controller(p)
        r=rollout(s,Factory(CommandSource(c,s)))
        log=c.activations
    else:
        r,c=run13(k,s)
        log=[]
    return dict(summarize(r),hash=fingerprint(r),family=k,events=log)
def test(n):
    verify()
    fold=T13/'rapid';src=fold/'state.npz'
    with np.load(src) as z:best=z['best']
    specs=list(fresh());save(fold/'specs.json',specs)
    assert not (fold/'data.json').exists()
    save(fold/'locked.json',dict(p=best,hashes=stamp([Path(__file__),H13/'train_rapid.py',src,fold/'specs.json',T13/'lock.json'])))
    with ProcessPoolExecutor(n) as pool:
        rows=list(pool.map(compare,[(k,s,best) for s in specs for k in ('p111','p112','p113','rapid')]))
    save(fold/'data.json',rows)
    for k in ('p111','p112','p113','rapid'):
        group=[x for x in rows if x['family']==k]
        print(k,[sum(r[f] for r in group) for f in ('alive','done','precise')],len(group),sum(len(r['events']) for r in group))
if __name__=='__main__':test(int(sys.argv[1]))
