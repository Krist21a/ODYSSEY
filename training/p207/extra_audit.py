from core207 import *
import p207.audit.replay as rp
from p207.audit.evaluate import paired,summarize
def runcheck(path):
    a=rp.read(path);b=rp.replay(a,independent=True);r,aux=rp.measures(b)
    return dict(r,file=path.relative_to(D).as_posix(),sha=rp.digest(path))
if __name__=='__main__':
    folder=D/'extra';folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as ex:
        for name,tag in [('match_test','match6'),('reserve_test','match0')]:
            rows=[]
            for t in ['tempo0',tag]:
                paths=sorted((R/name).glob(f'*_{t}.npz'));assert len(paths)==40
                v=list(ex.map(runcheck,paths));rows.append(v)
                put(folder/f'{name}_{t}.json',v)
                print(name,t,sum(r['reported_success'] for r in v),np.median([r['slip_mm_m'] for r in v]),flush=True)
            for a,b in zip(*rows):assert a['reset_sha256']==b['reset_sha256']
            put(folder/(name+'.json'),dict(summary=list(map(summarize,rows)),delta=paired(*rows)))
        for tag in ['Fast20','Match20']:
            paths=sorted((D/'traces').glob(f'*_{tag}.npz'));assert len(paths)==100
            v=list(ex.map(runcheck,paths[:8]));put(folder/f'{tag}.json',v);print(tag,len(v),flush=True)
