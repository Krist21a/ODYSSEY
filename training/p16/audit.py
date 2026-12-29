"""Replay the comparison inputs and independently check stored MuJoCo transitions."""
from league import *
import tempfile

def check(req):
    group,case,pols=req
    count=0; err=0.; paired=None; prev=0
    tests={}
    for mod,folder,tag in pols:
        path=OUT/'traces'/f"{group}_{case['seed']}_{tag}.npz"
        with np.load(path,allow_pickle=False) as saved:
            if paired is None:paired=str(saved['initial_sha256'])
            assert str(saved['initial_sha256'])==paired
            q,u,act,ctrl,ct=[saved[k] for k in ['qpos','qvel','action','ctrl','contact']]
            assert np.all(np.diff(saved['time'])>.019999) and np.all(np.diff(saved['time'])<.020001)
            if group=='old' and tag in ['fixed','ppo15']:
                old='fixed' if tag=='fixed' else 'trained'
                ref=HERE.parent/'runs/trial/eval/traces'/f"g9.81_{case['seed']}_{old}.npz"
                with np.load(ref) as archive:
                    for k in ['qpos','qvel','ctrl','contact']:
                        assert np.array_equal(archive[k],saved[k]),(path,k)
                prev+=1
            env=environment(case.get('horizon',200),9.81)
            obs=env.reset(case['seed'],case.get('push',False))
            scenario=json.loads(str(saved['scenario']))
            if 'amp' in case:
                assert abs(scenario['push_impulse']-case['amp'])<1e-8
                assert abs(scenario['push_angle']-case['angle'])<1e-8
                env.scenario=scenario;env._make_schedule()
            assert np.array_equal(env._schedule[:len(act)-1],saved['push'][1:])
            assert np.array_equal(q[0],env.data.qpos) and np.array_equal(u[0],env.data.qvel)
            assert saved['reason'].item() in ('timeout','fall')
            std=mod in ['fixed','latest']
            env.max_offset=.07 if std else 1.5
            if not std: pi=importlib.import_module(mod).Controller(load_param(folder))
            if mod=='latest': actor=baseline('latest')
            cmd=saved['cmd']
            for i in range(1,len(act)):
                if not std:a=pi.act(env,*cmd[i-1])/1.5
                elif mod=='fixed':a=np.zeros(29)
                else:a=np.asarray(actor(obs),dtype=np.float32)
                obs,_,fall,end,info=env.step(a)
                assert np.array_equal(a,act[i])
                assert np.array_equal(env.data.qpos,q[i]) and np.array_equal(env.data.qvel,u[i])
                assert np.array_equal(env.data.ctrl,ctrl[i]) and np.array_equal(ct[i],env._touch.any(1))
                assert (i==len(act)-1)==(fall or end)
            assert bool(saved['terminated'])==fall and bool(saved['truncated'])==end
            count+=len(q)-1
            if group in ['old','random','grid','quiet'] and tag in ('nostep','adaptive'):
                tests[tag]=(ctrl,bool(not std and pi.elapsed>=0),case['seed'])
    if tests:
        ctrl,triggered,seed=tests['adaptive']
        assert not tests['nostep'][1]
        alt=tests['nostep'][0]
        m=min(len(ctrl),len(alt))
        changed=np.flatnonzero((ctrl[:m]!=alt[:m]).any(axis=1))
        assert bool(len(changed))==triggered
        if triggered:
            assert changed[0]>scenario['push_start']
        info=dict(seed=seed,triggered=triggered,first_control_difference=int(changed[0]) if triggered else None)
    else: info=None
    return len(pols),count,prev,info

def main():
    with ProcessPoolExecutor(max_workers=9) as pool:
        res=[]
        for j,r in enumerate(pool.map(check,samples())):
            res.append(r)
            if j%40==39:print(j+1,'/208')
    tr=[r[3] for r in res if r[3] is not None]
    ans=dict(episodes=sum(x[0] for x in res),control_steps=sum(x[1] for x in res),
      historical_baselines=sum(x[2] for x in res),bitwise_equal=['action','qpos','qvel','ctrl','contact','termination'],
      adaptive_triggered=sum(x['triggered'] for x in tr),triggers=tr)
    print({k:v for k,v in ans.items() if k!='triggers'})
    (OUT/'audit.json').write_text(encode(ans),encoding='utf8')

if __name__=='__main__':main()
