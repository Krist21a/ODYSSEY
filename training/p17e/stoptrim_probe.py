"""Paired validation of a delayed alignment correction, using identical braking snapshots."""
from stop_fit import *
from stoptrim import START as INIT
def tested(a):
    dest=HOME/a.output
    dest.mkdir(parents=True,exist_ok=False)
    scenarios=[]
    for code in a.base:
        label,path=code.split('=',1)
        weights=np.load(HERE/path).tolist()
        for s in library(a.seed,a.count):
            scenarios.append(dict(s,trim_base=label,trim_params=weights))
    # Zero offsets reproduce stage 1 for a held stop.
    grid=[np.zeros_like(INIT),INIT.copy()]
    low=INIT.copy();low[:3]*=.55;low[6]=.44
    stiff=INIT.copy();stiff[:3]*=1.55;stiff[6]=.55;stiff[7]=.091
    relaxed=INIT.copy();relaxed[0]=1.65;relaxed[1]=1.2;relaxed[2]=.07;relaxed[6]=.57;relaxed[7]=.072
    grid.extend([low,stiff,relaxed])
    if a.guarded:
        grid=[np.zeros(12),np.array([1.05,.85,.43,.043,.040,.065,.59,.047,.05,.07,.094,1.32]),
              np.array([.89,.84,.44,.045,.041,.075,.70,.063,.00,.00,.070,1.24]),
              np.array([.80,.65,.53,.041,.034,.071,.86,.072,.05,.03,.065,1.25]),
              np.array([1.17,.87,.69,.058,.048,.10,.8,.06,.0,.0,.077,1.28])]
    if a.replay:
        spec=json.loads((HOME/a.replay/'config.json').read_text())
        scenarios=spec['cases']
        grid=[np.array(p) for p in spec['candidates']]
    (dest/'config.json').write_text(json.dumps(dict(cases=scenarios,candidates=[p.tolist() for p in grid])))
    with ProcessPoolExecutor(max_workers=4) as pool:
        starts=list(pool.map(init,scenarios))
        valid=[p for p in starts if p is not None]
        print('matched viable pre-braking prefixes',len(valid),flush=True)
        tests=np.array(list(pool.map(evaluate,[(p,s) for p in grid for s in valid]))).reshape(len(grid),len(valid),-1)
    logs=[]
    for i,t in enumerate(tests):
        groups={s['trim_base']:[] for s in scenarios}
        for row,p in zip(t,valid):
            groups[p[0]['trim_base']].append(row)
        rec={k:summary(v) for k,v in groups.items() if v}
        rec['all']=summary(t)
        logs.append(rec)
        print(i,rec,flush=True)
    tag=int(tests[:,:,0].mean(1).argmax())
    (dest/'score.json').write_text(json.dumps(dict(logs=logs,selected=tag,steps=int(tests[:,:,8].sum())),indent=1))
    np.savez(dest/'probe.npz',results=tests,seed=np.array([p[0]['seed'] for p in valid]),grid=np.array(grid))
    np.save(dest/'best.npy',grid[tag])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('output')
    a.add_argument('--base',nargs='+',default=['mixed=../p17/run/mixed/best.npy'])
    a.add_argument('--count',type=int,default=24)
    a.add_argument('--seed',type=int,default=1224970)
    a.add_argument('--guarded',action='store_true')
    a.add_argument('--replay',help='Re-use the exact development gait snapshots and inputs from this earlier folder.')
    tested(a.parse_args())
