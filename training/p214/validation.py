"""Frozen commands for walking, observation feedback for the fingers; perturb device only."""
from final214 import *
rng=np.random.default_rng(27014)
def test(arg):
    n,c=arg
    report=run(None,c)
    return dict(test=int(n),case=c,**report)
if __name__=='__main__':
    out=[]
    for tier in [1,2]:
        for k in range(16):
            dx,dy,dam,fr=rng.uniform(-1,1,4)
            q=dict(SCENE,dist=SCENE['dist']+dx*(.002 if tier==1 else .008),side=SCENE['side']+dy*(.002 if tier==1 else .008),
              damping=SCENE['damping']*(1+dam*(.05 if tier==1 else .20)),friction=SCENE['friction']*(1+fr*(.05 if tier==1 else .20)))
            out.append(q)
    (RUN/'cases.json').write_text(json.dumps(out,indent=1))
    with ProcessPoolExecutor(5) as pool:
        result=[]
        for row in pool.map(test,enumerate(out)):
            result.append(row)
            (RUN/'validation.json').write_text(json.dumps(result,indent=1))
            if len(result)%16==0:
                subset=result[-16:]
                print('group',len(result)//16,[(k,sum(bool(x[k]) for x in subset)) for k in ('task','aggregate','stable','pwr')],max(x['f'] for x in subset),max(x['imp'] for x in subset),flush=True)
    for k in ('task','aggregate'):
        ix=next((j for j,x in enumerate(result) if not x[k]),None)
        if ix is not None:run('example_'+k,out[ix])
