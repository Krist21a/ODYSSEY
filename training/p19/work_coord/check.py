"""No-gesture regression and causal-prefix equivalence on new engineering seeds."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train import *
def main():
    p=np.load(HOME/'best.npy')
    assert np.array_equal(p,coordination.default())
    scenario=scene(3109050,1,False)[0]
    scenario['cues']=[]
    baseline=simulate(scenario,None)
    wrapped=simulate(scenario,p)
    assert min(baseline.n,wrapped.n)==scenario['n']
    for k in ('q','u','ctrl','ct','phase'):
        assert np.array_equal(getattr(baseline,k),getattr(wrapped,k)),k
    changed=dict(scenario,cues=[[80,143,5],[143,178,3]])
    cue=simulate(changed,p)
    for k in ('q','u','ctrl','ct','phase'):
        assert np.array_equal(getattr(cue,k)[:81],getattr(wrapped,k)[:81]),k
    assert not np.array_equal(cue.ctrl[81:100],wrapped.ctrl[81:100])
    result=dict(no_cue_identical=True,matching_prefix=True,seed=scenario['seed'],
                prefix_ticks=80,no_cue_ticks=wrapped.n,checked_total=baseline.n+wrapped.n+cue.n,
                sha256=hashlib.sha256((HOME/'best.npy').read_bytes()).hexdigest())
    (HOME/'checks.json').write_text(json.dumps(result,indent=1))
    print(result)
if __name__=='__main__':main()
