from train205 import *
def locked():
    meta=read(R5/'choice.json')
    assert meta['signature']==sig5()
    with np.load(R5/'frozen.npz') as cp:
        assert str(cp['source'])==sha(R5/'choice.json')
        np.testing.assert_array_equal(cp['params'],meta['candidates'][int(np.argmin(meta['scores']))])
        return cp['params']
def trial5(job):
    c,tag,folder=job
    dest=R5/folder/f"{c['seed']}_{tag}.npz"
    if dest.is_file():
        with np.load(dest) as a:
            assert json.loads(str(a['scenario']))==c
            if tag=='P205':np.testing.assert_array_equal(a['policy205'],locked())
            r=json.loads(str(a['result']))
    else:
        assert tag=='P205'
        part=dest.with_name('partial_'+dest.name)
        r=run205(c,locked(),dest=part)
        part.replace(dest)
    return dict(tag=tag,trace=dest.name,dist=c['dist'],sha=sha(dest),**r)
def run_all():
    cfg=read(R5/'protocol.json');locked()
    jobs=[(c,tag,'traces') for i,c in enumerate(cfg['test']) for tag in (cfg['ablation'] if i<cfg['paired'] else ['P205'])]
    jobs+=[(c,'P205','extended') for c in cfg['extended']]
    put(R5/'evaluation.json',dict(jobs=jobs,frozen=sha(R5/'frozen.npz'),script=sha(Path(__file__)),protocol=sha(R5/'protocol.json')))
    rows=[]
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(trial5,jobs):
            rows.append(r)
            if len(rows)%8==0 or not r['success'] or len(rows)>132:
                print(len(rows),r['seed'],r['tag'],r['success'],r['fall'],round(r['cruise'],3),round(r['steady_cm'],2),r['position_error'],flush=True)
                put(R5/'trials.json',rows)
    put(R5/'trials.json',rows)
    reg=[r for r in rows[:132] if r['tag']=='P205']
    print('full',sum(r['success'] for r in reg),sum(r['fall'] for r in reg),len(reg),flush=True)
if __name__=='__main__':run_all()
