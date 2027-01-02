"""Inspect the first off-sole obstacle contact in one development run."""
import sys
import tempfile
from pathlib import Path
import numpy as np
from dev import case,ground,rollout,new_policy,CommandSource,Factory,Heights,Ranging,summarize
def probe(index,kind='riser',mode='height'):
    s=case(kind,index)
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder,ground(s) as g:
        c=new_policy('p112')
        if mode=='range':c=Ranging(c,g.model,g.data)
        elif mode=='height':
            h=Heights(g.model,g.data)
            previous=c.act
            c.act=lambda e,v,w,cue:h.apply(c,e,previous(e,v,w,cue),v,w,cue)
        else:raise ValueError(mode)
        path=Path(folder)/'probe.npz'
        r=rollout(s,Factory(CommandSource(c,s)),None,path)
        print(mode,kind,s['seed'],summarize(r)['reason'])
        # These fields exist only in the post-hoc diagnostics.
        with np.load(path,allow_pickle=False) as a:
            offsets=a['contact_offsets']
            pairs=a['contact_geom']
            positions=a['contact_pos']
            for tick,(lo,hi) in enumerate(zip(offsets,offsets[1:])):
                for k in range(lo,hi):
                    i,j=sorted(pairs[k])
                    if i>=g.floor_count or j in g._feet:continue
                    link=g.model.body(g.model.geom_bodyid[j]).name
                    print('First contact outside the soles, tick',tick,link,positions[k].round(5))
                    print('tick, left and right heel/toe height in mm')
                    for t in range(max(tick-8,0),tick+1):
                        print(t,(1000*r.heeltoe[t]).round(2).ravel())
                    return
if __name__=='__main__':
    for mode in ('range','height'):
        probe(int(sys.argv[1]) if sys.argv[1:] else 0,mode=mode)
