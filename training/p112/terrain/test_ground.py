"""Small independent checks for FK terrain estimation in MuJoCo."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core112 import *
from terrain.ground import GroundAdapter

class GroundProbe(Old):
    def __init__(self):
        super().__init__()
        self.ground=GroundAdapter(self)
        self.samples=[]
    def act(self,e,v=0.,w=0.,cue=0):
        self.ground.before(e)
        out=super().act(e,v,w,cue)
        g=self.ground
        self.samples.append([g.pitch,g.roll,g.elevation,g.rough,g.edge,self.tracker.strength,self.tracker.age])
        return g.after(e,out,v,w)
def spec(i,g,push=False):
    s=motion(7645000+i,[(220,[.203,.186,.24][i%3],0.)],[[105,6.,70.]] if push else [],.425+.065*(i%6),25,95)
    if i%2:s['cues']=[[31,97,3],[97,170,5],[170,245,6]]
    if isinstance(g,str):s['terrain']=g
    return s
def sim(i,g,actor,push=False):
    s=spec(i,g,push)
    slots=[]
    def build(p):
        c=actor()
        slots.append(c)
        return c
    if not isinstance(g,str):s['slope']=float(g)
    with ground(s):r=rollout(s,build)
    return r,slots[0]

def example(i,g,push):
    r,c=sim(i,g,GroundProbe,push)
    m=summarize(r)
    a=np.array(c.samples)
    print(i,g,int(push),GroundAdapter.gains,m['reason'],'pos',round(m['error_cm'],2),'tilt',round(m['peak_deg'],2),'grad',round(57.2958*c.ground.pitch,2),'edge',int((a[:,3]>0).sum()),'triggers',[v[0] for v in c.decisions],flush=True)
def range_examples():
    from terrain.range_step import Ranging
    from release112 import new_policy,CommandSource,Factory
    for i in range(4):
        s=spec(i,'riser')
        s['segments'][0]=[25,310,s['v'],0.];s['b']=310;s['n']=405
        with ground(s) as env:
            c=Ranging(new_policy('p112'),env.model,env.data)
            r=rollout(s,Factory(CommandSource(c,s)))
            m=summarize(r)
            print(s['seed'],r.n,m['reason'],np.round(r.q[-1,:3],2),round(m['peak_deg'],2),
                  round(c.max_delta,3),[v[0] for v in c.decisions],flush=True)
if __name__=='__main__':
    if '--ranges' in sys.argv:range_examples()
    else:
        args=[float(g) if g.replace('.','').lstrip('-').isnumeric() else g for g in sys.argv[1:] if g!='--push']
        for g in (args or [3.,-3.]):example(0,g,'--push' in sys.argv)
