"""Additional test after observing a regression at short intervals. No changes to the main release."""
from rapid113 import *
class Guard(Parent):
    # Diagnostic alternative. Temporarily drop the terminal preview objective after
    # observing consecutive onsets. Keep WBC, then re-enable the two-step planner.
    def __init__(self):
        super().__init__(gains(),flow=True)
        self.events=[];self.last13=-1000
    def act(self,e,v=0.,w=0.,cue=0):
        if self.tracker.age==1:
            if 14<=self.clock-self.last13<=58:self.events.append(self.clock)
            self.last13=self.clock
        self.servo.mode='no_mpc' if self.events and self.clock-self.events[-1]<45 else 'p113'
        return super().act(e,v,w,cue)
def check(work):
    k,s,_=work
    if k!='short':return compare(work)
    c=Guard()
    r=rollout(s,Factory(CommandSource(c,s)))
    return dict(summarize(r),hash=fingerprint(r),family=k,events=c.events)
def main(n):
    verify()
    home=T13/'rapid'
    with np.load(home/'state.npz') as z:best=z['best']
    specs=list(fresh());save(home/'specs.json',specs)
    assert not (home/'data.json').exists()
    save(home/'locked.json',dict(p=best,hashes=stamp([Path(__file__),H13/'rapid113.py',H13/'train_rapid.py',home/'state.npz',home/'specs.json',T13/'lock.json'])))
    keys=('p111','p112','p113','rapid','short')
    with ProcessPoolExecutor(n) as pool:
        rows=list(pool.map(check,[(k,s,best) for s in specs for k in keys]))
    save(home/'data.json',rows)
    rng=np.random.default_rng(113955)
    board={}
    for k in keys:
        group=[x for x in rows if x['family']==k]
        ref=[x for x in rows if x['family']=='p113']
        record={}
        for f in ('alive','done','precise'):
            diff=np.asarray([a[f]-b[f] for a,b in zip(group,ref)])
            record[f]={'count':sum(x[f] for x in group),'paired_delta':diff.mean(),'interval':np.quantile(rng.choice(diff,(5000,len(diff))).mean(axis=1),[.025,.975])}
        record['different']=sum(a['hash']!=b['hash'] for a,b in zip(group,ref))
        board[k]=record
        print(k,[record[f]['count'] for f in ('alive','done','precise')],len(group),record['different'])
    save(home/'results.json',board)
if __name__=='__main__':main(int(sys.argv[1]))
