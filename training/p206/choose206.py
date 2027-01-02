from validate206 import *
def configs():
    return [dict(early=True),dict(early=True,shift=-.18,arc=.086),dict(early=True,shift=-.12,arc=.09,foot_gain=.45),dict(early=False)]
if __name__=='__main__':
    jobs=[(dict(scenario(i,'regular'),**opt),seed,j) for seed in [61601,61602,61603] for j,opt in enumerate(configs()) for i in range(2163120,2163128)]
    batch(jobs,'selection',8)
    rows=read(R6/'selection.json')
    def key(x):
        s,j=x;sel=[r for r in rows if r['netseed']==s and r['config']==j]
        return (sum(r['success'] for r in sel),np.mean([r['reward'] for r in sel]))
    s,j=max([(s,j) for s in [61601,61602,61603] for j in range(4)],key=key)
    print('selected',s,j,key((s,j)))
    a=np.load(R6/f'es{s}.npz');np.savez(R6/'frozen.npz',**dict(a),config=json.dumps(configs()[j]))
    put(R6/'choice.json',dict(seed=s,config=configs()[j],sha=sha(R6/'frozen.npz'),criterion='success count then mean reward, 8 development episodes'))
