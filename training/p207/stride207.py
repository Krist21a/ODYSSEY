"""Additional calibration, actual rates compared against a fixed external command of 0.405 m/s."""
from tempo207 import *
def model(k,delay,dv):
    # Feature 20 is the centered requested speed, feature 15 the constant.
    # Absorb a small feedforward bias into the learned weights. No command or time edit.
    w=load('tempo0');slow=load('tempo1')
    w['rate']+=delay*(slow['rate']-w['rate'])
    for name in ['B','rate','W']:w[name][15]+=dv/.05*w[name][20]
    np.savez(R/f'stride{k}.npz',**w)
def brief(a):
    return dict(success=sum(r['success'] for r in a),strict=sum(r['end_in_gate'] and r['stable'] for r in a),fall=sum(r['fall'] for r in a),**{k:np.median([r[k] for r in a if r[k]!=None]) for k in ['gap','cadence','cruise']})
if __name__=='__main__':
    options=[(lag,boost) for lag in [.75,1.,1.19,1.32] for boost in [.014,.021,.029,.038]]
    rows=[]
    with ProcessPoolExecutor(10) as ex:
        for k,(lag,boost) in enumerate(options):
            model(k,lag,boost)
            a=go(f'stride{k}',[case(i,.405,4. if i%4<2 else 7.) for i in range(2172700,2172708)],ex,'stride_dev')
            info=dict(k=k,lag=lag,bias=boost,**brief(a))
            print(k,*[round(float(info[f]),3) for f in ['success','strict','fall','cruise','gap','cadence']],flush=True)
            rows.append(dict(**info,records=a));put(R/'stride_dev.json',rows)
        def key(r):
            return (r['success']-1.5*r['fall'],r['gap']-.036*abs(r['cadence']-113)-150*abs(r['cruise']-.411)+r['strict']*.1)
        top=max(rows,key=key);tag=f"stride{top['k']}"
        put(R/'stride_choice.json',dict(tag=tag,dev=top))
        for name in ['tempo0',tag]:
            a=go(name,[case(i,.405,4. if i<2178620 else 8.) for i in range(2178600,2178640)],ex,'stride_test')
            put(R/f'stride_test_{name}.json',a);print(name,brief(a),flush=True)
