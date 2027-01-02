"""Replay frozen controllers on a new paired case and the blinded locked benchmark."""
from control204 import *
def verify():
    meta=read(R4/'selection.json')
    with np.load(R4/'frozen.npz') as cp:
        assert str(cp['source'])==sha(R4/'selection.json')
        name,k=meta['candidates'][int(np.argmin(meta['scores']))]
        np.testing.assert_array_equal(cp['weights'],k);assert int(cp['net'])==name
    for p in (W4/'control204.py',W4/'fit204.py',W4/'lab/sole.py',R4/'protocol.json',*[R4/f'net{s}.npz' for s in [20401,20402,20403]]):
        assert sha(p)==meta['sources'][p.name]
    cfg=read(R4/'protocol.json')
    files=read(R4/'trials.json');assert len(files)==158
    for i,r in enumerate(files):
        assert sha(R4/('traces' if i<148 else 'extended' if i<156 else 'diagnostic')/r['trace'])==r['sha']
    c=cfg['test'][6]
    ref=next(r for r in files if r['seed']==c['seed'] and r['tag']=='P204')
    r=run204(c)
    assert r['hash']==ref['hash'] and r['success']
    print('A | controller replay',c['seed'],r['hash'],r['control'])
    from p210.trial import run210
    cross=T/'p210/cross/traces'
    for stem,cond in [('2510500_P204','locked'),('2510501_P203','normal')]:
        with np.load(cross/f'{stem}_{cond}_active.npz') as a:
            case=json.loads(str(a['scenario']));expected=json.loads(str(a['result']))
        import tempfile
        with tempfile.TemporaryDirectory(dir=R4) as tmp:
            dst=Path(tmp)/'check.npz'
            now=run210(case,cross/f'{stem}_normal_old.npz',dest=dst)
            for key in ['success','action','decision_t','power','peak','stable','tripped','safe']:assert now[key]==expected[key],key
            with np.load(dst) as a,np.load(cross/f'{stem}_{cond}_active.npz') as b:
                for key in ('qpos','qvel','ctrl','contacts2','power2','device2','obs'):np.testing.assert_array_equal(a[key],b[key])
            print('B | simulation and decision identical',stem,cond,now['action'],now['peak'])
if __name__=='__main__':verify()
