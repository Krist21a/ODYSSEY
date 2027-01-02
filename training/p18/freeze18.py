"""Freeze one checkpoint using only the development suite."""
from screen18 import *
if __name__=='__main__':
    w={name:np.load(RUN/name/'best.npy') for name in ('mimic1','mimic2')}
    rows=screen(w,RUN/'selection')
    stats={}
    for k in w:
        a=[x for x in rows if x['method']==k]
        stats[k]=[sum(x['alive'] for x in a),sum(x['precise'] for x in a),np.mean([x['objective'] for x in a])]
    name=max(w,key=stats.get)
    np.save(RUN/'chosen.npy',w[name])
    save(RUN/'selection/choice.json',dict(scores=stats,name=name,sha256=digest(RUN/'chosen.npy')))
    print('Selected',name,stats[name],digest(RUN/'chosen.npy'))
