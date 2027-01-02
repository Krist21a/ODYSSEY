from lab import *
def cases(rng,it,count,valid):
    batch=[]
    for j in range(count):
        seed=int(rng.integers(267000,282000) if valid else rng.integers(232000,264000))
        if valid:
            kind=['sill','shards','lane','riser','riser','gap','gap','gap','riser','high'][j]
            v=[.185,.20,.219,.193,.219,.190,.20,.216,.20,.210][j]
            n=310
        else:
            kind=['riser','gap',('shards' if it%2 else 'sill'),'lane','high'][j]
            if it%5==4 and j==2:kind='high'
            v=float(rng.uniform(.183,.222))
            n=232
        batch.append(case(seed,v,0.,(),n,24,48 if valid else 29,mu=float(rng.uniform(.47,.74)),terrain=kind))
    return batch

def score(r,s):
    t,ct,ft,low,fall,wall,bad,hit=r
    length=(s['b']-s['a'])*DT*s['v']
    reached=max(0.,min(1.,(t[-1,0]-t[0,0])/(.85*length)))
    feet_x=float(np.min(ft[-1,:,0])-.04)
    finish=bool(feet_x>min(length*.77,.66) and not (wall or bad or fall))
    speed=t[-8:,10].mean()
    bonus=np.exp(-10*speed-5*abs(t[-1,1])-.9*t[-1,4])
    return float(.29*loss_score(r,s)+6.*reached+3.*finish+2.*finish*bonus-1.7*fall-2.*(wall or bad)
                 -.9*min(1.,abs(t[-1,1])/.15)-.8*min(1.,abs(t[-1,3])/.35))
