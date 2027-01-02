"""Exploratory late swing excursion using physical hip and ankle targets, no root edits."""
import control206 as main
from pilot206 import *
class Sweep(Rolling):
    def place(self,d,ac,eta,support,i):
        ac=super().place(d,ac,eta,support,i)
        ph=self.b.phase+self.right*np.pi
        blend=slow((i-50)/50)*slow((eta-.45)/.89)
        self.swing=getattr(self,'swing',np.zeros(2))
        for side,j in enumerate((0,6)):
            f=ph-side*np.pi
            # Advance hip before impact. Retain heel pitch and unload after heel strike.
            target=self.advance*max(0.,math.cos(f-1.04))**2*blend
            self.swing[side]+=(.32 if not support[side] else .19)*(target-self.swing[side])
            ac[j]-=self.swing[side];ac[j+4]+=self.swing[side]
        return ac
def job(arg):
    c,adv,save=arg
    main.Rolling=Sweep;Sweep.advance=adv
    r=run206(c,dest=(R6/'excursion'/f"{c['seed']}_{adv}.npz" if save else None))
    return dict(advance=adv,case=c,**r)
def go(q,ex,path):
    rows=[]
    for r in ex.map(job,q):
        rows.append(r);put(R6/f'{path}.json',rows)
        if len(rows)%4==0:
            a=rows[-4:];print(path,r['advance'],r['case']['shift'],sum(x['success'] for x in a),sum(x['fall'] for x in a),*[round(np.median([v[k] for v in a]),3) for k in ['cruise','step_cm','cadence','sample_slip','brake_sway']],flush=True)
    return rows
if __name__=='__main__':
    choices=[(adv,shift) for adv in [.0,.018,.035,.054,.078] for shift in [0.,-.32]]
    with ProcessPoolExecutor(7) as ex:
        rows=go([(dict(scenario(i,'regular'),shift=shift),adv,False) for adv,shift in choices for i in range(2163300,2163304)],ex,'sweepdev')
        def score(k):
            g=rows[4*k:4*k+4]
            return (sum(r['success'] for r in g),np.mean([r['step_cm']-.018*r['sample_slip']-.06*r['cadence']-.17*r['brake_sway'] for r in g]))
        best=max(range(2,len(choices)),key=score);adv,shift=choices[best]
        put(R6/'sweep_choice.json',dict(advance=adv,shift=shift))
        go([(dict(scenario(i,'regular'),shift=s),a,True) for a,s in [(0.,0.),(adv,shift)] for i in range(2168400,2168416)],ex,'sweeptest')
