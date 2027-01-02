"""Read-only acceptance test for both recorded releases and the final policy."""
from final202 import *
from train202 import CP,signature
def main():
    base.verify()
    with np.load(CP) as state,np.load(Q/'selected.npz') as policy:
        assert int(state['updates'])==5 and int(state['episodes'])==105 and int(state['steps'])==86043
        assert json.loads(str(state['sources']))==signature() and str(policy['source'])==sha(CP)
        tune=read(Q/'tune.json')
        np.testing.assert_array_equal(policy['params'],tune['candidates'][np.argmin(tune['scores'])])
    cfg=read(A/'calibration.json')
    assert cfg['upstream']==sha(Q/'selected.npz') and cfg['policy']==sha(H/'hold202.py')
    assert read(A/'protocol.json')['source']==sha(A/'calibration.json')
    data=read(A/'results.json');assert len(data)==74
    for r in data:assert sha(A/'traces'/r['trace'])==r['sha']
    for p in ('holdout','challenge'):
        m=read(A/p/'manifest.json')
        for name,digest in m['sources'].items():
            assert sha(A/'traces'/name)==digest and sha(A/'forces'/name)==m['forces'][name]
    for n in ['P20_P201','P202']:
        for r in read(Q/'test'/(n+'.json')):assert sha(Q/'test/traces'/r['trace'])==r['sha']
    print('Verified training, calibration and both evaluation groups',flush=True)
    c=case_list()[-1];f=read(A/'movie.json')
    assert sha(A/'movie.npz')==f['sha256']
    b=corrected(c,cfg['chosen'],tail=f['result']['tail'])
    assert b['hash']==f['result']['hash'] and b['success']
    print('Matched release controller',b['hash'],b['power_on'],b['control'],flush=True)
    assert audit(A/'movie.npz')['power']
    import subprocess
    subprocess.run([sys.executable,'-B',str(A/'film_final.py'),'--check'],check=True)
if __name__=='__main__':main()
