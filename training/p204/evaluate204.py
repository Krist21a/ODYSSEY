from control204 import *
def eval_one(job):
    c,tag,folder=job
    path=R4/folder/f"{c['seed']}_{tag}.npz"
    if path.exists():
        with np.load(path) as a:
            assert json.loads(str(a['scenario']))==c
            r=json.loads(str(a['result']))
    else:
        tmp=path.with_name(path.stem+'_part.npz')
        if tag=='P203':r=run203(c,policy(),dest=tmp)
        else:r=run204(c,variant=tag,dest=tmp)
        tmp.replace(path)
    return dict(tag=tag,trace=path.name,sha=sha(path),dist=c['dist'],request=c.get('request',.43),**r)
def launch():
    cfg=read(R4/'protocol.json')
    with np.load(R4/'frozen.npz') as a:
        assert str(a['source'])==sha(R4/'selection.json')
        assert sha(W4/'control204.py')==read(R4/'selection.json')['sources']['control204.py']
    n=cfg['paired']
    paired=[(c,tag,'traces') for tag in ('P204','P203','plan','mocap') for c in cfg['test'][:n]]
    regular=[(c,'P204','traces') for c in cfg['test'][n:]]
    extended=[(c,'P204','extended') for c in cfg['extended']]
    diag=[]
    for f in [Z/'test/traces/2108311_P203.npz',Z/'corridor/2112302_P203.npz']:
        diag.append((json.loads(str(np.load(f)['scenario'])),'P204','diagnostic'))
    jobs=paired+regular+extended+diag
    put(R4/'evaluation.json',dict(frozen=sha(R4/'frozen.npz'),protocol=sha(R4/'protocol.json'),script=sha(Path(__file__)),jobs=jobs))
    rows=[]
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(eval_one,jobs,chunksize=1):
            rows.append(r)
            if len(rows)%8==0 or not r['success'] or len(rows)>148:
                print(len(rows),r['seed'],r['tag'],r['success'],r['fall'],round(r['cruise'],3),round(r['steady_cm'],2),flush=True)
                put(R4/'trials.json',rows)
    put(R4/'trials.json',rows)
if __name__=='__main__':launch()
