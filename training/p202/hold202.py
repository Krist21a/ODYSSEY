"""Post-training support-width experiment. Frozen P2.0.2 until both feet accept weight."""
from motor202 import *
import motor202
A=H/'stance'
class Hold(Terminal):
    def act(self,d,u,eta,support,com):
        out=super().act(d,u,eta,support,com)
        if eta>-.48:return out
        if not hasattr(self,'saved'):
            if not all(support) or eta<-.80:return out
            self.saved=np.clip(.5*(d.qpos[14]-d.qpos[8])-.024,-.035,.078)
            self.at=eta
        h=slow((self.at-eta)/.51)
        for b,sign in ((1,-1),(5,1)):
            diff=.5*(out[b]-out[b+6])
            offset=(sign*self.gain*self.saved-diff)*h
            out[b]+=offset;out[b+6]-=offset
        return out
def corrected(c,gain,**kw):
    class Run(Hold):pass
    Run.gain=gain
    original=motor202.Terminal
    try:
        motor202.Terminal=Run
        return drive(c,np.load(Q/'selected.npz')['params'],variant='width',**kw)
    finally:motor202.Terminal=original
def test(item):
    c,g=item
    r=corrected(c,g)
    return dict(gain=g,**r)
if __name__=='__main__':
    cases=read(RUN/'cases.json')['tune']
    gains=[.68,.90,1.10]
    with ProcessPoolExecutor(6) as ex:rows=list(ex.map(test,[(c,g) for g in gains for c in cases]))
    values=[]
    for g in gains:
        rr=[r for r in rows if r['gain']==g]
        score=np.mean([r['slip_mm']+200*r['position_error']+1000*(not r['success']) for r in rr])
        values.append(score)
        print(g,sum(r['success'] for r in rr),score,np.round([r['slip_mm'] for r in rr],1))
    put(A/'calibration.json',dict(rows=rows,objective=values,chosen=gains[np.argmin(values)],upstream=sha(Q/'selected.npz'),policy=sha(H/'hold202.py')))
