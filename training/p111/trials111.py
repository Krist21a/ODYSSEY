"""Prospective groups, historical regressions and stress tests. All files local."""
from core111 import *
def trials():
    for kind,s in panel(6812200,96):
        yield 'push',kind,s
    for i in range(16):
        yield 'brake','brake_gesture',spec_at(6844700+i,'brake')
    for i in range(12):
        seed=6852700+i
        rng=np.random.default_rng(seed+123)
        v=[.18,.225,.265,.29][i%4]
        yield 'street','walk',motion(seed,[(int(rng.integers(235,280)),v,0.)],mu=rng.uniform(.419,.78),start=29,stop=105)
        seed=6863000+i;w=.2*(1 if i%2 else -1)
        s=motion(seed,[(100,.18,w),(82,.253,0.),(83,0.,0.),(142,.198,-w)],mu=rng.uniform(.41,.79),start=29,stop=105)
        s['cues']=[[32+k*57,89+k*57,int(c)] for k,c in enumerate(rng.permutation(np.arange(1,8)))]
        yield 'chain','chain',s
    for g,c,s in load(TEST/'specs.json'):
        if g=='new' or g=='example':yield 'history',c,s
def train_panel():
    for kind,s in panel(6525100,42):yield kind,s
    for i in range(12):yield 'brake_extra',spec_at(6544700+i,'brake')
def stress():
    # Pairs of terrains / sensor conditions use identical base commands.
    for i in range(12):
        seed=6921500+i;w=0.;v=[.177,.206,.246][i%3]
        s=motion(seed,[(246,v,w)],mu=.475+i*.023,start=25,stop=95)
        if i%2:s['cues']=[[31,100,2],[100,189,6],[189,256,7]]
        yield 'reference',s
        yield 'shards',dict(s,terrain='shards')
        yield 'slope',dict(s,slope=3. if i%2==0 else -3.)
        yield 'noisy',dict(s,noise=1)
        yield 'delayed',dict(s,delay=1)
        u=dict(s,pulses=[[92,5.8 if i%2 else 6.55,i*30.0]])
        yield 'push_clean',u
        yield 'push_noise',dict(u,noise=1)
        yield 'push_delay',dict(u,delay=1)
