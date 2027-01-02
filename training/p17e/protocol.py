"""P1.7E held-out conditions; do not import this file from trainers or development screens."""
from sim17e import motion
import numpy as np
GROUPS={'straight':24,'curve':24,'tempo':24,'restart':16,'push':32,'brake':32,'sill':8,'shards':8,'riser':8}
def heldout():
    for k,(group,N) in enumerate(GROUPS.items()):
        for j in range(N):
            seed=1790000+k*1000+j
            rng=np.random.default_rng(seed+692991)
            n=int(rng.integers(166,248))
            direction=1 if j%2==0 else -1
            v=rng.uniform(.162,.263);w=rng.uniform(.159,.312)*direction
            mu=rng.uniform(.385,.83);a=25;stop=int(rng.integers(90,111))
            terrain='flat';pulses=[]
            if group=='straight':parts=[(n,v,0.)]
            elif group=='curve':parts=[(n,v,w)]
            elif group=='tempo':
                parts=[(int(rng.integers(66,93)),rng.uniform(.145,.194),0.),
                       (int(rng.integers(75,109)),rng.uniform(.276,.355),0. if (j//2)%2==0 else w*.65),
                       (int(rng.integers(68,99)),rng.uniform(.166,.23),w if j%4<2 else -w*.65)]
            elif group=='restart':
                parts=[(int(rng.integers(104,137)),v,0. if j%4<2 else w),(int(rng.integers(76,86)),0.,0.),
                       (int(rng.integers(108,154)),rng.uniform(.167,.258),-w)]
            elif group in ('push','brake'):
                w=0. if j%4<2 else w
                parts=[(n,v,w)]
                if group=='push':
                    pulses=[(int(rng.integers(45,a+n-56)),rng.uniform(4.,10.),rng.uniform(-180,180))]
                else:
                    pulses=[(a+n+int(rng.integers(-7,10)),rng.uniform(3.,8.),rng.uniform(-180,180))]
            else:
                terrain=group;parts=[(int(rng.integers(239,260)),rng.uniform(.178,.217),0.)]
            yield group,motion(seed,parts,pulses,mu,a,stop,terrain)
