from lab import *
def cases(rng,it,count,valid):
    out=[]
    for j in range(count):
        seed=int(rng.integers(171000,193000) if valid else rng.integers(201000,231000))
        i=j if valid else j+it
        v=float(rng.uniform(.153,.22))
        w=[0.,.28,0.,-.27][i%4]
        first=int(rng.integers(38,78))
        mag=float(rng.uniform(5.4,12.))
        deg=float(rng.uniform(-180,180))
        if valid:
            deg=[180.,90.,0.,-90.,135.,-55.,95.,-145.,90.,0.,-90.,180.][j]
            mag=[11.,9.,10.,8.,10.,8.,6.,10.,11.,6.,7.,10.][j]
        hits=[[first,mag,deg]]
        if i%4!=0:
            hits.append([first+int(rng.integers(36,69)), float(rng.uniform(4.,8.)),deg+float(rng.uniform(75.,240.))])
        if not valid and it%3==2 and j==0:hits=[]
        out.append(case(seed,v,w,hits,252 if valid else 216,23,49 if valid else 39,mu=float(rng.uniform(.315,.865))))
    return out
def score(r,s):
    t=r[0]
    if r[4]:return loss_score(r,s)-1.
    z,y=features(r,s);err=z[-1]-y[-1]
    hold=t[-10:]
    return loss_score(r,s)+1.8*np.exp(-np.sum(err**2*[34.,55.,18.]))+.7*np.exp(-16*hold[:,10].mean()-hold[:,8].mean())
