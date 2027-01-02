"""Read-only P2.0.3 acceptance test from a stand-alone archive."""
from release203 import *
import subprocess
def main():
    base.verify();params=policy()
    with np.load(CP) as a:
        assert int(a['steps'])==84253 and int(a['updates'])==5 and int(a['episodes'])==105
        assert json.loads(str(a['sources']))==signature()
    assert str(np.load(Z/'selected.npz')['source'])==sha(CP)
    assert read(E3/'protocol.json')['policy']==sha(Z/'frozen.npz')
    for tag in ('film','holdout','challenge'):
        folder=J/'lab'/tag
        meta=read(folder/'manifest.json')
        for k in ('scripts','raw'):
            for name,h in meta[k].items():assert sha(T/name)==h,name
        for k in ('forces','kinematics'):
            for name,h in meta[k].items():assert sha(folder/k/name)==h,name
    print('Verified dynamics, training and paired evaluation files',flush=True)
    rows=read(Z/'corridor/results.json')
    assert len(rows)==24
    for r in rows:assert sha(Z/'corridor'/r['path'])==r['source']
    film=read(Z/'movie.json')
    assert sha(Z/'movie.npz')==film['sha256']
    result=run203(case_list()[-1],params,tail=film['result']['tail'])
    assert result['success'] and result['hash']==film['result']['hash']
    assert audit(Z/'movie.npz')['power']
    print('Matched controller',result['hash'],result['control'],flush=True)
    for code in ('make.py','close.py'):
        subprocess.run([sys.executable,'-B',str(J/'film'/code),'--check'],check=True)
if __name__=='__main__':main()
