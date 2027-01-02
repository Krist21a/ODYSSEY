"""Load relief. Operates only from additional simulated tactile pads and the current controller clock."""
from final214 import *
class Relief(Sensor):
    def __init__(self,p,opt):
        super().__init__(p);self.opt=opt;self.trigger=None;self.sum=0.
    def adjust(self,i,cmd,u):
        cmd=super().adjust(i,cmd,u)
        if self.first is None or i>1210:return cmd
        self.sum+=.02*self.fn.sum()
        cap,pmax,dx,op,ticks=self.opt
        if self.trigger is None and (self.sum>cap or self.fn.sum()>pmax):self.trigger=i
        if self.trigger is None:return cmd
        a=ease((i-self.trigger+1)/ticks)*ease((1185-i)/42)
        cmd=cmd.copy();cmd[22:29]-=kin()[i,:,0]*a*dx
        cmd[[29,31,33,35]]-=a*op*np.array([.6,1,1,1])
        return cmd
opts=[(1.82,4.12,.012,.09,8),(1.82,4.12,.021,.05,6),(1.82,4.12,.005,.16,6),(1.82,4.12,.016,0.,7),(1.82,4.12,0.,.14,6)]
def simulate(c,opt=None,log=False):
    p=np.load(RUN/'adaptive_best.npz')['p']
    law=Sensor(p[13:]) if opt is None else Relief(p[13:],opt)
    trial=Trial(c,log).walk().play(ctrl(p[:13]),law=law)
    return trial,law
def sweep(j):
    c=json.loads((RUN/'cases.json').read_text())[j]
    p=np.load(RUN/'adaptive_best.npz')['p']
    u=ctrl(p[:13]);a=Trial(c).walk().play(u,last=960)
    rows=[]
    for k,opt in enumerate(opts):
        law=Relief(p[13:],opt)
        b=a.clone().play(u,first=961,last=1221,law=law)
        rows.append(dict(case=j,opt=k,trigger=law.trigger,**b.report()))
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:results=list(pool.map(sweep,range(16,32)))
    (RUN/'sweep.json').write_text(json.dumps(results,indent=1))
    for i in range(len(opts)):
        rows=[x[i] for x in results]
        print(i,len([x for x in rows if x['pwr'] and x['imp']<2.5]),sum(x['pwr'] for x in rows),max(x['imp'] for x in rows),max(x['f'] for x in rows),sum(x['pair']>=50 for x in rows))
