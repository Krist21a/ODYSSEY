"""Independent 2 ms integrations of the two supplemental experiments."""
from learn import *
from arm.audit import audit
def one(job):
    p,digest,expected,case=job
    assert sha(p)==digest
    with np.load(p) as z:
        assert json.loads(str(z['scenario']))==case
        assert all(v==expected[k] for k,v in json.loads(str(z['result'])).items())
    result=audit(p)
    assert result['trace_sha256']==expected['hash']
    if case['locked']:assert not result['power']
    return result
def main():
    jobs=[]
    v=RUN/'extra';p=RUN/'probe'
    a=read(v/'protocol.json');b=read(p/'spec.json')
    assert sources()==a['original'] and b['controller']==sha(D/'frozen.npz')
    assert all(sha(T/f)==h for f,h in a['advance'].items())
    assert b['source']==sha(HERE/'probe.py')
    for x in read(v/'results.json'):
        case=next(c for c in a['cases'] if c['seed']==x['seed'])
        jobs.append((v/'traces'/x['filename'],x['sha256'],x,case))
    for x,(case,variant) in zip(read(p/'results.json')['rows'],b['jobs'],strict=True):
        assert variant==x['variant']
        jobs.append((p/'traces'/x['trace'],x['sha'],x,case))
    assert len(jobs)==len(set(j[0] for j in jobs))==86
    rec=[]
    with ProcessPoolExecutor(3) as pool:
        for item in pool.map(one,jobs):
            rec.append(item)
            if len(rec)%12==0:print('Checked',len(rec),flush=True)
    summary=dict(count=len(rec),steps=sum(x['substeps'] for x in rec),contact_rows=sum(x['fixture_contact_rows'] for x in rec))
    put(HERE/'research/extra_audit.json',dict(**summary,checks=rec))
    print(summary,flush=True)
if __name__=='__main__':main()
