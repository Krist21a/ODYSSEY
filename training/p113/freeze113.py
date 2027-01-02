"""Compare trained candidates on development routes only. Lock before evaluation."""
from policy113 import *
def paths():
    local=('core113.py','fit113.py','controller113.py','policy113.py','control/mpc.py','control/wbc.py',
       'train113.py','blend13/flow.py','terrain13/height.py','evaluate113.py','freeze113.py','run/mpc/state.npz',
       'run/reference.npz','run/dev/specs.json','run/eval/specs.json','run/frozen.npz')
    return [H13/f for f in local]+[STORE/'freeze.json',HERE12/'terrain/range_step.py',HERE12/'cases112.py',TRAIN/'p17e/measures.py',HOME/'fit110.py',HOME/'diagnostics/paired.py',P/'adaptive111.py']
def verify():
    previous_seal()
    z=load(T13/'lock.json')
    for path,h in z['fingerprint'].items():
        assert digest(ROOT/path)==h, path
    return z
def trial(work):
    key,p,g,s=work
    r,c=run13('p113',s,p)
    m=summarize(r)
    # Reward staying up and finishing; break ties by slip, endpoint, attitude and recovery.
    m['score']=3.4*m['alive']+1.4*m['precise']+.73*m['done']+.36*m['stopped']-.34*min(m['error_cm']/20,1.)-.12*min(m['slip_mm']/220,1.)-.26*min(m['peak_deg']/28.,1.)+.26*m['n']/s['n']
    return dict(m,variant=key,suite=g,wbc=c.servo.calls)
def candidates():
    with np.load(T13/'mpc/state.npz') as d:
        a,b=d['best'],d['origin']+d['mean']*d['scale']
        init=d['origin']
    # A low-bandwidth alternative with reduced nominal gait interference.
    calm=.5*(a+b)
    calm[6]=.009
    calm[9]*=.60
    calm[:6]*=.74
    return {k:np.clip(p,LOW,HIGH) for k,p in dict(best=a,mean=b,moderate=calm,initial=init).items()}
def select(n):
    previous_seal()
    dest=T13/'frozen.npz'
    assert not dest.exists()
    for k,h in load(T13/'mpc/config.json')['hashes'].items():assert digest(ROOT/k)==h,k
    before=stamp([p for p in paths() if p!=dest])
    dev=load(T13/'dev/specs.json')
    opts=candidates()
    board={};records=[]
    with ProcessPoolExecutor(n) as pool:
        for name,x in opts.items():
            rows=list(pool.map(trial,[(name,x,g,s) for g,s in dev]))
            value=np.mean([r['score'] for r in rows])
            board[name]=dict(score=value,alive=sum(y['alive'] for y in rows),precise=sum(y['precise'] for y in rows),
                triple=sum(y['precise'] for y in rows if y['suite']=='triple'))
            print(name,board[name],flush=True)
            records.extend(rows)
            save(T13/'dev/selection.json',records)
    selected=max(opts,key=lambda k:board[k]['score'])
    assert before==stamp([p for p in paths() if p!=dest])
    np.savez(dest,gains=opts[selected],candidate=selected,ref=digest(T13/'reference.npz'))
    save(T13/'lock.json',dict(selected=selected,dev=board,fingerprint=stamp(paths())))
    print('Locked',selected,digest(dest))
    verify()
if __name__=='__main__':select(int(sys.argv[1]))
