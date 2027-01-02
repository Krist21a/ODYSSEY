from sim210 import *
def trial(tup):
    f,b,l=tup
    c=dict(nominal(2510100),damping=b,friction=f,locked=bool(l))
    a=Sim(c,template(c['seed']))
    rows=[]
    for v in [.20,.33,.60]:
        z=a.fork();z.inspect(round(10/v),v)
        peak=z.mon.peak_l;probe=z.mon.lever
        for depth in ([0] if l else [.0,.015,.030]):
            q=z.fork()
            if l:q.ramp('reject')
            elif depth==0:q.ramp('press')
            else:q.press(depth)
            r=q.score()
            rows.append([v,depth,peak,probe,r['peak'],r['max_angle'],r['impulse'],r['power'],r['stable']])
    return [tup,np.round(rows,4).tolist()]
if __name__=='__main__':
    with ProcessPoolExecutor(5) as ex:
        for arg,r in ex.map(trial,[(1,1,1),(1,1,0),(6,3,0),(20,2,0),(1,8,0),(13,6,0),(35,12,0),(60,22,0)]):
            print(arg,r,flush=True)
            with open(R/'calibration.jsonl','a') as f: print(json.dumps([arg,r]),file=f)
