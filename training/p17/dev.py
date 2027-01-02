"""Unscored engineering grid; not the evaluation split."""
from lab import *
from field import course
def specs():
    tasks=[]
    for g in [9.81,4.]:
        for v,w in [(.205,0),(.18,.34),(.175,-.31),(0,.34)]:
            tasks.append((f'{g}_clean_{v}_{w}',case(479401,v,w,[],290,25,54,g)))
        for ang in [180,0,90,-90,135,-45]:
            for amp in ([8.,12.] if g==9.81 else [5.,7.]):
                tasks.append((f'{g}_{ang}_{amp}',case(479402,.2,0,[(73,amp,ang)],260,25,55,g)))
    for kind in ['shards','sill','gap','riser','lane','route','high']:
        tasks.append((kind,course(479017,kind)))
    for ang in [180,0,90,135]:
        tasks.append(('multi'+str(ang),case(479302,.195,.22,[(57,8.,ang),(126,6.,ang-110)],262,25,49,9.81,.42)))
    return tasks
def one(req):
    (tag,s),roster=req
    out=[tag]
    for var in roster:
        mod,_,path=var.partition(':')
        t,ct,ft,low,fall,wall,bad,hit=rollout(s,mod,params(path or None))
        status='F' if fall else '!'
        if not fall and not wall and not bad and np.all(ct[-8:]) and t[-8:,10].mean()<.09:status='.'
        out.append('%s %.2f %.2f %d %d'%(status,t[-1,0],t[-1,1],math.degrees(t[-1,3]-t[0,3]),math.degrees(t[:,4].max())))
    return ' | '.join(out)
if __name__=='__main__':
    jobs=specs()
    mode=sys.argv[1]
    if mode=='field': jobs=jobs[32:39]
    if mode=='low':jobs=jobs[16:32]
    if mode=='push':jobs=jobs[:16]+jobs[-4:]
    with ProcessPoolExecutor(max_workers=7) as pool:
        for p in pool.map(one,[(x,sys.argv[2:]) for x in jobs]):print(p,flush=True)
