"""Complete the control-frame qpos/qvel checks for every supplementary rollout."""
from check206 import *
from concurrent.futures import ProcessPoolExecutor

def one(entry):
    p=T/entry['path']
    assert entry['sha']==digest(p)
    with np.load(p) as f:
        c=json.loads(str(f['scenario']))
        count=exact(c,f)
    assert count==entry['steps']*10
    return dict(path=entry['path'],sha=entry['sha'],steps=count)

if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        for name in ['flat','factor','long']:
            out=O/name
            data=read(out/'checked.json')
            result=[];todo=[]
            for r in data:
                if r['replay_steps']:
                    assert r['replay_steps']==r['steps']*10
                    result.append(dict(path=r['path'],sha=r['sha'],steps=r['replay_steps']))
                else:todo.append(r)
            for x in pool.map(one,todo):
                result.append(x)
                if len(result)%10==0:print(name,len(result),flush=True)
            assert len(set(r['path'] for r in result))==len(data)
            write(out/'integration.json',dict(verified=len(result),physics_steps=sum(z['steps'] for z in result),
                tests=sorted(result,key=lambda x:x['path']),script=digest(Path(__file__)),helper=digest(O/'check206.py')))
            print(name,len(result),'passed',flush=True)
