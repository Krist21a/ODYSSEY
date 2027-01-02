"""Paired development comparison on the P1.12 host, separate from P1.13 results."""
from pathlib import Path
import sys,json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
ROOT13=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT13.parents[1]/'p112'))
from cases112 import uneven,slope
from core112 import ground,rollout,summarize,fingerprint,digest,encode,motion
from release112 import new_policy,CommandSource,Factory
from terrain.range_step import Ranging
from height import Heights

def case(kind,i):
    if kind=='slope':return slope(8640300+i,i)
    if kind=='level':return motion(8640400+i,[(192,.212,0.)],mu=.62,start=27,stop=96)
    assert kind in ('riser','shards')
    return uneven((8640000 if kind=='riser' else 8640200)+i,i,kind)

def run(t):
    kind,i,mode=t
    s=case(kind,i)
    h=None
    with ground(s) as g:
        c=new_policy('p112')
        if mode=='range':c=Ranging(c,g.model,g.data)
        elif mode=='height':
            h=Heights(g.model,g.data)
            original=c.act
            def apply(e,v,w,cue):
                return h.apply(c,e,original(e,v,w,cue),v,w,cue)
            c.act=apply
        else:assert mode=='p112'
        r=rollout(s,Factory(CommandSource(c,s)))
    a=summarize(r)
    return dict(seed=s['seed'],kind=kind,mode=mode,hash=fingerprint(r),alive=a['alive'],
                precise=a['precise'],reason=a['reason'],unsafe=a['unsafe'],error_cm=a['error_cm'],
                max_delta=h.max_delta if h else None,exposures=h.exposures if h else None,
                selections=len(c.decisions))

def main():
    tracks=[('riser',range(18)),('shards',range(10)),('slope',(8,11)),('level',(0,))]
    out=[]
    with ProcessPoolExecutor(2) as pool:
        for k,ii in tracks:
            for mode in (('height','range') if k in ('riser','shards') else ('p112','height')):
                rows=list(pool.map(run,[(k,i,mode) for i in ii]))
                out.extend(rows)
                print(k,mode,dict(Counter(x['reason'] for x in rows)),
                      'alive',sum(x['alive'] for x in rows),'unsafe',sum(x['unsafe'] for x in rows),flush=True)
    for x in out:
        if x['mode']=='p112':
            y=next(z for z in out if z['mode']=='height' and z['seed']==x['seed'])
            assert x['hash']==y['hash'] and y['exposures']==0
    payload=dict(host='p112',purpose='development',sensor_sha256=digest(ROOT13/'height.py'),rows=out)
    target=ROOT13/'development.json'
    if target.exists():
        assert json.loads(target.read_text(encoding='utf8'))==json.loads(encode(payload))
        print('Reproduced',len(out),'development rows')
    else:
        with target.open('x',encoding='utf8') as f:f.write(encode(payload)+'\n')
if __name__=='__main__':main()
