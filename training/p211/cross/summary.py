"""Clustered paired differences for the final 8 initial states, not 56 independent robots."""
from pathlib import Path
import numpy as np,json,hashlib
D=Path(__file__).resolve().parent/'endstroke'
def get(path):return json.loads(path.read_text('utf8'))
def stats():
    x=get(D/'results.json');b=get(D/'base/results.json')
    assert len(x)==len(b)==56
    for d,rows in [(D,x),(D/'base',b)]:
        for r in rows:
            if r['arrival']:
                f=d/f"{r['seed']}_{r['condition']}.npz"
                assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha']
    assert all((a['seed'],a['condition'])==(c['seed'],c['condition']) for a,c in zip(x,b))
    op=lambda rows:[r for r in rows if r['operable']]
    ix=np.random.default_rng(2521700).integers(0,8,size=(20000,8))
    result={}
    for k in ('peak','impulse','success','budget'):
        dif=np.array([float(a[k])-float(c[k]) for a,c in zip(op(x),op(b))]).reshape(8,5)
        boot=dif.mean(1)[ix].mean(1)
        result[k]=[float(dif.mean()),*np.percentile(boot,[2.5,97.5]).tolist()]
    result['verified_physics_steps']=sum(r['steps2'] for r in x+b)
    (D/'deltas.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result)
if __name__=='__main__':stats()
