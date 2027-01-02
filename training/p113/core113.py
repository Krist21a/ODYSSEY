"""P1.13 shares immutable P1.11/P1.12 assets, timing and scoring."""
import sys
from pathlib import Path
H13=Path(__file__).resolve().parent
sys.path.insert(0,str(H13.parent/'p112'))
from select112 import *
from select112 import seal as previous_seal
from cases112 import chain,uneven,slope
from evaluate19 import hand_stats
sys.path.insert(0,str(H13))
T13=H13/'run'
E13=T13/'eval'
VERSIONS=('p111','p112','p113')
def stamp(paths):return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}

def feature(ph,v,w,vf,wf,idle):
    a=math.sin(ph);b=math.cos(ph)
    return np.outer([1.,v/.22,w/.23,vf/.22,wf/.23,idle],
                    [1.,b,a,b*b-a*a,2*a*b,math.cos(3*ph),math.sin(3*ph),math.cos(4*ph),math.sin(4*ph)]).ravel()
def rot(q):
    x,y=hz(q)
    return np.array([[x,-y],[y,x]])

def suites():
    for label,s in panel(9113000,48):yield 'push',label,s
    for i,s in enumerate(scenarios(9123000,48)):yield 'triple','triple',s
    for i in range(18):yield 'chain','hand',chain(9133000+i,i)
    for i in range(10):
        yield 'walk','walk',motion(9143000+i,[(271,[.18,.22,.265][i%3],0.)],mu=.446+.032*i,start=25,stop=99)
    for i in range(12):yield 'slope','push' if i>=8 else 'clear',slope(9153000+i,i)
    for j,k in enumerate(('shards','riser')):
        for i in range(16):yield k,'hand' if i%2 else 'walk',uneven(9163000+1000*j+i,i,k)
    for i,s in enumerate(scenarios(9173000,16)):
        # Challenge: successive impulses with less than one second to recover.
        s['pulses'][1][0]=s['pulses'][0][0]+28+2*(i%6)
        s['pulses'][2][0]=s['pulses'][1][0]+35+2*(i%7)
        yield 'burst','short_interval',s
def development():
    for label,s in panel(8953000,12):yield 'push',s
    for i,s in enumerate(scenarios(8963000,24)):
        if i>=18:
            s['pulses'][1][0]=s['pulses'][0][0]+33+i%7
            s['pulses'][2][0]=s['pulses'][1][0]+37+i%11
        yield 'triple',s
    for i in range(6):yield 'chain',chain(8973000+i,i)
    for i in (0,5,8,11):yield 'slope',slope(8983000+i,i)
if __name__=='__main__':
    previous_seal()
    a=list(suites())
    assert len(a)==len(set(s['seed'] for g,k,s in a))==184
    save(E13/'specs.json',a)
    save(T13/'dev/specs.json',list(development()))
    print(Counter(g for g,k,s in a))
