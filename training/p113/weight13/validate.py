"""Freeze on development then compare with the unmodified P1.13 on new seeds."""
from study import *
from freeze113 import verify
def choose():
    verify()
    data=load(DIR/'refine.json')
    ref=reference()
    params=data['params']
    metrics=[summary([x for x in data['rows'] if x['id']==i]) for i in range(len(params))]
    base=metrics[0]
    def loss(m):
        # Median distances to the training reference, with one-sided control costs.
        target=sum(abs(m[k]-ref[k])/w for k,w in (
            ('width',.038),('phase',.037),('cadence',14.),('amp',.04)))
        safety=100*(3-m['alive'])+30*(3-m['precise'])
        extra=sum(max(0.,m[k]-base[k])/w for k,w in (
            ('slip_mm',3.),('peak_deg',.55),('path_mean_cm',.33),('error_cm',.4)))
        return target+safety+extra
    scores=[loss(m) for m in metrics]
    idx=int(np.argmin(scores))
    print('loss',np.round(scores,3),'chosen',idx,params[idx])
    assert idx!=0
    save('choice',dict(base_sha=digest(T13/'frozen.npz'),code_sha=digest(DIR/'transfer.py'),params=params[idx],id=idx,scores=scores,metrics=metrics))
def compare():
    verify()
    lock=load(DIR/'choice.json')
    assert digest(T13/'frozen.npz')==lock['base_sha']
    assert digest(DIR/'transfer.py')==lock['code_sha']
    with ProcessPoolExecutor(2) as pool:rows=batch(pool,[None,lock['params']],list(range(9760000,9760012)))
    pairs=[rows[:12],rows[12:]]
    assert all(a['seed']==b['seed'] for a,b in zip(*pairs))
    nums=[summary(g) for g in pairs]
    wins={k:sum(bool(b[k]<a[k]) for a,b in zip(*pairs) if k in a and k in b) for k in ('cadence','width','slip_mm','peak_deg','path_mean_cm','error_cm')}
    print('P1.13',nums[0],'candidate',nums[1],'lower',wins)
    save('validation',dict(choice_sha=digest(DIR/'choice.json'),summary=nums,lower=wins,rows=rows))
if __name__=='__main__':
    if 'freeze' in sys.argv:choose()
    if 'test' in sys.argv:compare()
