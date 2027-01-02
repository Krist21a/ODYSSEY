from probe import *
from brake208 import BrakeState
def evaluate(job):
    tag,c,modes=job;m,feet=scene();br=net(tag)
    d=reset(m,feet,c);st=BrakeState(c);floor=m.geom('floor').id;trail=[]
    i=0
    while c['dist']-d.qpos[0]>.70 and i<1100 and not fail(d.qpos):
        trail.append(observe(m,feet,d,floor));advance(d,m,st,br,i);i+=1
    out=[]
    for j in modes:
        a=copy.copy(d);b=copy.deepcopy(st);b.mode=j;local=trail[-16:]
        for t in range(i,i+250):
            local.append(observe(m,feet,a,floor))
            if c['dist']-a.qpos[0]<.077 or fail(a.qpos):break
            advance(a,m,b,br,t)
        if not fail(a.qpos):
            row=finish(a,m,feet,c,b,br,t,local)
            row.update(mode=j,case=c,forecast=b.forecast)
        else:
            row=dict(mode=j,case=c,fall=True,strict=False,ok=False,stable=False)
        out.append(row)
    return out
def summary(rows):
    out={}
    for k in sorted(set(r['mode'] for r in rows)):
        a=[r for r in rows if r['mode']==k]
        b=[r for r in a if not r['fall']]
        out[k]=dict(n=len(a),**{key:sum(x[key] for x in a) for key in ('ok','strict','fall','stable')},
                    **{key:float(np.median([x[key] for x in b]).round(3)) for key in ('miss','sway','back','duration','dx','stop_room','sy')},
                    unload=sum(x['unload'] for x in b))
    return out
def run():
    tag=sys.argv[1];first=int(sys.argv[2]);n=int(sys.argv[3]);modes=list(map(int,sys.argv[4].split(',')))
    print('modes:',modes)
    jobs=[(tag,case(2183000+i,[.405,.405,.405,.38,.426][i//2%5],3.+.109*(i%11)),modes) for i in range(first,first+n)]
    rows=[]
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(evaluate,jobs):
            rows.extend(r)
            if len(rows)%(8*len(modes))==0:
                print(len(rows),flush=True)
                put(H/f'eval_{tag}_{first}.json',dict(summary=summary(rows),rows=rows))
    put(H/f'eval_{tag}_{first}.json',dict(summary=summary(rows),rows=rows))
    for k,v in summary(rows).items():print(k,v)
if __name__=='__main__':run()
