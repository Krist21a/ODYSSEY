from lab import *
def cases(rng,it,count,valid):
    jobs=[]
    for j in range(count):
        seed=int(rng.integers(301000,324000) if valid else rng.integers(341000,367000))
        v=float(rng.uniform(.145,.212))
        w=[0.,.275,0.,-.29][(it+j)%4]
        if valid:
            w=[0.,.305,-.30,.28,0.,-.30,0.,.245,-.27,.295,0.,0.][j]
            mag=[0.,0.,0.,0.,5.,4.,7.,5.,6.,5.,4.,6.][j]
            deg=[0.,0.,0.,0.,0.,75.,180.,-90.,-150.,-60.,0.,90.][j]
        else:
            mag=0. if j==0 and it%2==0 else float(rng.uniform(2.,7.2))
            deg=float(rng.uniform(-180,180))
        t=int(rng.integers(45,86))
        jobs.append(case(seed,v,w,[[t,mag,deg]] if mag else [],257 if valid else 206,24,52 if valid else 40,g=4.,mu=.60))
    return jobs
def score(r,s):
    t=r[0]
    z,y=features(r,s);err=z[-1]-y[-1]
    return loss_score(r,s)+1.8*np.exp(-np.sum(err**2*[50.,60.,21.]))+.75*np.exp(-12*t[-10:,10].mean()-t[-10:,8].mean())
