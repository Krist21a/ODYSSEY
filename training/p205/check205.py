from balance205 import *
def verify():
    k=locked()
    cfg=read(R5/'support/protocol.json')
    assert cfg['source']==sha(R5/'frozen.npz') and cfg['code']==sha(ROOT5/'balance205.py')
    for row in read(R5/'trials.json'):
        folder='extended' if row['group']=='extended' else 'traces'
        assert sha(R5/folder/row['trace'])==row['sha']
    for row in read(R5/'support/results.json'):assert sha(R5/'support'/row['trace'])==row['sha']
    for seed in (2155107,2158100):
        src=R5/'support'/f'{seed}_support.npz'
        with np.load(src) as a:
            c=json.loads(str(a['scenario']));r=json.loads(str(a['result']))
        rep=balanced(c);assert rep['hash']==r['hash'] and rep['success']
        print('exact',seed,rep['hash'],rep['control'],flush=True)
    for key,h in read(T/'p211/run/provenance.json')['sha256'].items():assert sha(T/key)==h,key
    from p211.guard211 import run211guard
    root=T/'p211/cross/combined'
    import tempfile
    with tempfile.TemporaryDirectory(dir=R5) as tmp:
        for name in ('2521600_normal','2521604_locked'):
            src=root/(name+'.npz');dst=Path(tmp)/src.name
            with np.load(src) as a:
                c=json.loads(str(a['scenario']))
                r=run211guard(c,root/(str(c['seed'])+'.npz'),dest=dst)
                with np.load(dst) as b:
                    for key in ['qpos','qvel','ctrl2','contacts2','device2','power2','proprio2']:
                        np.testing.assert_array_equal(a[key],b[key])
                print('exact',name,r['action'],r['peak'],r['success'],r['safe'],flush=True)
if __name__=='__main__':verify()
