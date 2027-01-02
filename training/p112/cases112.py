"""Development and new paired scenes. No replay of episodes used in angular-momentum fitting."""
from core112 import *
def chain(seed,i):
    rng=np.random.default_rng(seed+504)
    w=(1. if i%2 else -1.)*rng.uniform(.162,.226)
    s=motion(seed,[(104,.198,w),(87,.234,0.),(78,0.,0.),(143,.208,-w)],mu=rng.uniform(.431,.792),start=29,stop=105)
    order=rng.permutation(np.arange(1,8))
    boundaries=[32,95,144,197,258,315,372,444]
    s['cues']=[[int(a),int(b),int(c)] for a,b,c in zip(boundaries[:-1],boundaries[1:],order)]
    return s
def slope(seed,i):
    angle=[3.,-3.,2.25,-2.25,3.5,-3.5][i%6]
    v=[.181,.213,.242][(i//2)%3]
    rng=np.random.default_rng(seed+73)
    s=motion(seed,[(239,v,0.)],mu=rng.uniform(.46,.79),start=27,stop=98)
    s['slope']=angle
    if i%4<2:s['cues']=[[31,110,2],[110,182,6],[182,257,7]]
    if i>=8:s['pulses']=[[110,float(rng.uniform(4.1,6.6)),92. if i%2 else -86.]]
    return s
def uneven(seed,i,key):
    rng=np.random.default_rng(seed+1)
    v=float(rng.uniform(.184,.244))
    s=motion(seed,[(math.ceil(1.14/v/DT),v,0.)],mu=rng.uniform(.435,.755),start=26,stop=104,terrain=key)
    if i%2:s['cues']=[[28,103,1],[103,188,6],[188,s['b']+12,7]]
    return s
def suites():
    for label,s in panel(8212000,60):yield 'push',label,s
    for i,s in enumerate(scenarios(8222000,24)):yield 'triple','triple',s
    for i in range(18):yield 'chain','hand',chain(8232000+i,i)
    for i in range(6):
        yield 'walk','walk',motion(8242000+i,[(255,[.18,.22,.265][i%3],0.)],mu=.45+.052*i,start=25,stop=91)
    for i in range(12):yield 'slope','push' if i>=8 else 'clear',slope(8252000+i,i)
    for j,k in enumerate(('shards','riser')):
        for i in range(8):yield k,'hand' if i%2 else 'walk',uneven(8262000+1000*j+i,i,k)
def selectset():
    for label,s in panel(7910000,18):yield 'push',s
    for s in scenarios(7920000,12):yield 'triple',s
    for i in range(4):yield 'chain',chain(7930000+i,i)
def seal_cases():
    a=list(suites())
    assert len(a)==len(set(s['seed'] for g,k,s in a))==136
    save(E12/'specs.json',a)
    save(STORE/'dev/specs.json',list(selectset()))
    print(Counter(g for g,k,s in a))
if __name__=='__main__':seal_cases()
