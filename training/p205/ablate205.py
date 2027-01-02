"""Independent development check of half-cycle reduction and late stance capture."""
from train205 import *
def options():
    a=[]
    for t,n,e,arc in [(6.09,11.56,.34,.145),(6.08,11.77,.335,.205),(6.05,11.91,.328,.19),(6.185,12.025,.31,.20),(6.13,12.03,.357,.09)]:
        k=init5.copy();k[[0,2,3,1]]=t,n,e,arc;a.append(k)
    return a
if __name__=='__main__':
    cfg=cfg5()
    with ProcessPoolExecutor(3) as ex:
        rows=list(ex.map(fitone,[(0,i,k,cfg['train'][n]) for i,k in enumerate(options()) for n in (0,6,10)]))
        put(R5/'alternatives.json',dict(candidates=options(),rows=rows,scores=aggregate(rows,5)))
        for i in range(5):
            part=rows[i*3:i*3+3];print(i,sum(r['success'] for r in part),np.round(np.median([[r[k] or 0 for k in ['cruise','steady_cm','extra','reversal','brake_sway','position_error','slip_mm','cost']] for r in part],axis=0),3))
