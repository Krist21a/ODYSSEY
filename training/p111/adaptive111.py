"""Follow-up after the first triple-push stress test. Preserve the original release.
Scale added arm motion by current tilt and gestural load, with low-pass gain changes.
No future cue, time to stop, measured external force or exposure count is used.
"""
from sequence111 import bank
from core111 import *
from release111 import Controller, FixedArms,active
from eval111 import seal
from collections import Counter
AD=R/'adaptive'
# Abduction, pitch / elbow excursion, asymmetry, load-dependent attenuation, waist.
PROFILES={'full':(1.,1.,1.,0.,1.),'soft':(.55,.35,.36,.22,1.),
          'open':(.78,.14,.12,.18,1.),'guard':(.71,.61,.54,.66,.68),
          'compact':(.40,.35,.32,.50,.65)}
class Adaptive(Controller):
    def __init__(self,p=None):
        super().__init__()
        if p is None:p=setting()
        self.config=PROFILES[p];self.attenuation=1.
    def act(self,e,v=0.,w=0.,cue=0):
        ab,reach,asym,feedback,waist=self.config
        q=e.data.qpos;u=e.data.qvel
        tilt=2.*math.hypot(q[4],q[5])+.045*math.hypot(u[3],u[4])
        moving=min(1.,math.hypot(u[21],u[28])/2.)
        demand=min(1.,max(0.,(tilt-.036)/.13)+.19*moving+.14*(cue!=0)+.24*(v==0))
        self.attenuation+=.26*(1.-feedback*demand-self.attenuation)
        x=active();a=self.attenuation
        self.params[2]=x[2]*ab*a
        self.params[3]=x[3]*asym*a
        self.params[4:8]=x[4:8]*(reach*a)
        self.params[8:11]=x[8:11]*waist
        return super().act(e,v,w,cue)
@lru_cache(maxsize=1)
def setting():
    f=load(AD/'lock.json')
    assert f['student']==digest(R/'student.npz') and f['script']==digest(Path(__file__))
    return f['selected']
def scenarios(first,n):
    # Separate random seeds. Same eight gestures as the exploratory panel, with
    # speeds, turn rates, pause length, contact friction, pulse onset and sign varied.
    for j in range(n):
        seed=first+j;rng=np.random.default_rng(seed+130)
        w=float(rng.uniform(.13,.235))*(1. if j%2 else -1.)
        seq=[(134,rng.uniform(.183,.237),w),(123,rng.uniform(.195,.259),0.),
             (int(rng.integers(78,95)),0.,0.),(158,rng.uniform(.185,.245),-w),(77,.194,0.)]
        phi=(1. if j%4<2 else -1.)*rng.uniform(65.,116.)
        directions=[phi,rng.uniform(-180.,180.),-phi+rng.uniform(-33.,33.)]
        pulses=[[t+int(rng.integers(-12,13)),rng.uniform(3.85,7.35),a] for t,a in zip((83,215,470),directions)]
        s=motion(seed,seq,pulses,rng.uniform(.412,.806),27,110)
        s['cues']=[[29,65,7],[65,145,3],[145,199,1],[199,278,6],[278,363,7],[363,433,2],[433,524,4],[524,618,5]]
        if j%2:
            for cue in s['cues']:cue[-1]={3:4,4:3,1:2,2:1}.get(cue[-1],cue[-1])
        yield s
def one(job):
    cat,s,label=job
    impl={'full':Controller,'no_arms':FixedArms}.get(label,Adaptive)
    r=rollout(s,impl,None if label in ('full','no_arms','adaptive') else label)
    row=dict(summarize(r),suite=cat,seed=s['seed'],family=label,hash=fingerprint(r))
    row['exposures']=sum(r.n>=t+5 for t,_,_ in s['pulses'])
    row['early']=[];row['late']=[]
    for t,_,_ in s['pulses']:
        if r.n<t+68:continue
        for key,left,right in (('early',1,31),('late',46,69)):
            a=slice(t+left,t+right)
            z=r.q[a,19:]-STAND[12:]-r.human[a]
            row[key].append(float(np.rad2deg(np.sqrt(np.mean(z**2)))))
    return row
def run(workers):
    seal()
    AD.mkdir(exist_ok=True)
    assert not (AD/'lock.json').exists()
    dev=list(scenarios(7120000,28))
    test=[('triple',s) for s in scenarios(7271000,48)]+[('single',s) for _,s in panel(7319700,60)]
    test.extend([('nominal',dict(s,pulses=[])) for s in list(scenarios(7382700,8))])
    save(AD/'dev_specs.json',dev);save(AD/'specs.json',test)
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(one,[('dev',s,k) for s in dev for k in PROFILES]))
        save(AD/'dev.json',rows)
        ranks={}
        for k in PROFILES:
            a=[r for r in rows if r['family']==k]
            # Survival and precise stopping, with a small penalty for late upper-body tracking.
            score=sum(2.5*r['alive']+r['precise']+.25*r['done']-.022*min(8.,float(np.mean(r['late'])) if r['late'] else 8.) for r in a)
            ranks[k]=float(score)
            print('dev',k,score,[sum(r[f] for r in a) for f in ('alive','precise')],flush=True)
        selection=max(ranks,key=ranks.get)
        save(AD/'lock.json',dict(selected=selection,ranks=ranks,student=digest(R/'student.npz'),source=digest(R/'final.npz'),script=digest(Path(__file__)),test=digest(AD/'specs.json')))
        print('selected',selection,flush=True)
        rows=list(pool.map(one,[(g,s,k) for g,s in test for k in ('full','no_arms','adaptive')]))
    save(AD/'episodes.json',rows)
    for g in ('triple','single','nominal'):
        for k in ('full','no_arms','adaptive'):
            a=[r for r in rows if r['family']==k and r['suite']==g]
            print(g,k,len(a),[sum(r[f] for r in a) for f in ('alive','done','precise','exposures')],Counter(r['reason'] for r in a))
    for i in range(0,len(rows),3):
        if rows[i]['suite']=='nominal':assert len({v['hash'] for v in rows[i:i+3]})==1
if __name__=='__main__':run(int(sys.argv[1]))
