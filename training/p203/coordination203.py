"""Joint jerk split by approach vs active manipulation, plus coupling of forward wrist and trunk angle."""
from common203 import *
from measures201 import filt
def calc(path):
    with np.load(path) as a,np.load(J/'lab/holdout/kinematics'/path.name) as h:
        r=json.loads(str(a['result']));tag=path.stem.split('_')[-1]
        t=a['time'];v=a['qvel'][:,6:35];s=r['approach_done']
        jerk=np.diff(filt(filt(v,7),7),2,axis=0)/.0004
        transition=(t>s-1.4)&(t<s+1.4)
        work=np.isin(a['phase'],('lift','door','clear','lever','release','lower'))
        def score(seg,sl):
            x=jerk[seg[1:-1],sl]
            return float(np.sqrt(np.mean(x*x))) if x.size else None
        w=a['wrists'][:,1,0]-a['qpos'][:,0]
        return dict(seed=r['seed'],tag=tag,transition_whole=score(transition,slice(None)),transition_right=score(transition,slice(22,29)),
            work_whole=score(work,slice(None)),work_right=score(work,slice(22,29)),
            corr=float(np.corrcoef(w[work],h['trunk_deg'][work])[0,1]) if work.any() else None)
if __name__=='__main__':
    rows=[calc(E3/'traces'/f"{c['seed']}_{n}.npz") for c in regular() for n in ('P201','P202','P203')]
    m={}
    for n in ('P201','P202','P203'):
        group=[r for r in rows if r['tag']==n]
        m[n]={k:np.median([r[k] for r in group if r[k]!=None]) for k in list(group[0])[2:]}
        print(n,m[n])
    put(E3/'coordination.json',dict(medians=m,rows=rows))
