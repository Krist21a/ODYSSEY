"""Fixed P1.9 test panel. Import only once the candidate is frozen."""
from space19 import *
from suite18 import heldout_actions,heldout_walking
def tests():
    # Same unit, route, randomized initial posture and friction in each pair.
    for k,v in enumerate((.174,.218,.260,.310)):
        for i in range(12):
            seed=3890100+k*100+i
            rng=np.random.default_rng(seed+309)
            spec=motion(seed,[(int(rng.integers(265,314)),v,0.)],mu=float(rng.uniform(.409,.804)),start=30,stop=110)
            yield 'level','speed%03d'%int(round(1000*v)),spec
    for i in range(16):
        seed=3891000+i
        rng=np.random.default_rng(seed+4914)
        a,b,c,d=rng.integers([84,93,83,107],[121,121,101,139])
        w=(1 if i%2 else -1)*float(rng.uniform(.18,.241))
        parts=[(a,.172,0.),(b,.263,w),(c,0.,0.),(d,.199,-w),(88,.224,0.)]
        s=motion(seed,parts,mu=float(rng.uniform(.43,.796)),start=31,stop=116)
        t=int(rng.integers(38,65));stop=s['b']+int(rng.integers(-20,13))
        actions=[]
        for g in rng.permutation(np.arange(1,8)):
            u=min(t+int(rng.integers(58,98)),stop)
            if u-t<=15:break
            actions.append([t,u,int(g)]);t=u
        s['cues']=actions
        yield 'chain','sequence',s
    for k,s in heldout_actions():yield 'action',k,s
    for k,s in heldout_walking():yield 'walk',k,s
