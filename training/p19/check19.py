"""Offline integrity and causality checks. No additional optimization steps."""
from evaluate19 import *
import subprocess,importlib
from archive19 import files
def checks():
    report={}
    for name,program in [('strideA','train19.py'),('strideB','adapt19.py'),('reflex','recover19.py')]:
        dst=RUN/name;cfg=load(dst/'config.json')
        for f,h in cfg['hashes'].items():assert digest(ROOT/f)==h,(name,f)
        prog=[json.loads(l) for l in (dst/'progress.jsonl').read_text().splitlines()]
        with np.load(dst/'state.npz') as state:
            assert np.array_equal(state['best'],np.load(dst/'best.npy'))
            assert np.linalg.norm(state['origin']-state['best'])>1.e-6
            assert state['steps']==prog[-1]['steps'] and int(state['iteration'])==len(prog)
        cmd=[sys.executable,'-B',str(HERE/program),'--id',name,'--generations','0','--resume']
        for k in ['pop','batch','interval','sigma','valid','seed','stage']:
            cmd.extend(['--'+k,str(cfg[k])])
        done=subprocess.run(cmd,check=True,capture_output=True)
        report[name]=dict(generations=len(prog),best=int(np.argmax([x['best_dev'] for x in prog]))+1,
            steps=prog[-1]['steps'],valid_steps=prog[-1]['valid_steps'],resume=done.returncode==0)
    logs=[json.loads(l) for l in (HERE/'work_coord/fit/progress.jsonl').read_text().splitlines()]
    report['coordination']=dict(generations=len(logs),steps=logs[-1]['steps'],valid_steps=logs[-1]['valid_steps'])
    choice=load(RUN/'selection/choice.json')
    assert digest(RUN/'policy.npz')==choice['sha256'] and choice['name']==max(choice['value'],key=choice['value'].get)
    report['release']=choice['name'];report['policy']=choice['sha256']
    with np.load(RUN/'policy.npz') as z:
        assert np.array_equal(z['parameters'],choice['candidates'][choice['name']])
    episodes=load(EVAL/'episodes.json')
    saved={(x['seed'],x['family']):x['hash'] for x in episodes}
    prior=load(TRAIN/'p18/run/eval/episodes.json')
    cnt=0
    for r in prior:
        if r['method']!='actor18':continue
        assert r['states']==saved[r['seed'],'p18'];cnt+=1
    assert cnt==224 and len(episodes)==len(saved)==752
    safe=load(RUN/'safety/choice.json')
    assert digest(RUN/'final.npz')==safe['sha256']
    report['final']=safe
    assert len(load(EVAL/'ungated.json'))==48
    report.update(p18_identical=cnt,episodes=len(episodes))
    s=list(tests())[50][-1]
    r=perform('p19',s)
    assert fingerprint(r)==saved[s['seed'],'p19']
    altered=dict(s,cues=s['cues'][:1])
    b=perform('p19',altered)
    tick=s['cues'][1][0]+1
    assert np.array_equal(r.q[:tick],b.q[:tick]) and np.array_equal(r.ctrl[:tick],b.ctrl[:tick])
    assert not np.array_equal(r.q[tick:],b.q[tick:])
    report['causal_prefix_frames']=tick
    proof=load(EVAL/'reproduction.json')
    avg=[]
    for item in proof:
        k,m=item['seed'],item['name']
        f=EVAL/f'traces/{k}_{m}.npz'
        assert digest(f)==item['sha256']
        with np.load(f,allow_pickle=False) as src:
            z=dict(src)
        q=z['qpos'];v=z['qvel'];act=z['ctrl']
        assert all(np.isfinite(x).all() for x in z.values() if x.dtype.kind=='f')
        assert z['com'].shape==(len(q),3) and np.allclose(np.diff(z['time']),DT)
        assert z['load'].shape==(len(q),2) and z['contact_offsets'][-1]==len(z['contact_geom'])
        assert hashlib.sha256(q.tobytes()+v.tobytes()+act.tobytes()).hexdigest()==saved[k,m]
        assert np.array_equal(z['cue'],schedule(json.loads(str(z['scenario']))))
        assert bool(z['terminated'])!=bool(z['truncated'])
        avg.append(float(np.mean(z['load'][25:].sum(1))))
    report.update(traces_matched=len(proof),force_range_N=[min(avg),max(avg)])
    model=environment('flat').model
    assert model.nq==36 and model.nv==35 and model.nu==29 and model.opt.timestep==.002
    report.update(g1=digest(ROOT/'ASTERIA/assets/unitree_g1/g1.xml'),g1_weight_N=model.body_mass.sum()*9.81,
                  control_dt=DT,physics_dt=model.opt.timestep)
    if (EVAL/'video.json').exists():
        v=load(EVAL/'video.json')
        assert v['frames']==v['decoded'] and digest(EVAL/'G1_P19.mp4')==v['sha256']
        report['video_frames']=v['frames']
        if (EVAL/'bake_check.json').exists():
            b=load(EVAL/'bake_check.json')
            assert b['nframes']==2*v['frames'] and b['maxerror']<1.e-5
            report['blender_frames']=b['nframes']
    for f in files():assert f.is_file(),f
    print(report)
    if '--save' in sys.argv:save(EVAL/'checks.json',report)
if __name__=='__main__':checks()
