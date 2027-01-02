"""Offline release checks. Require only the supplied archive and the Python environment."""
from evaluate18 import *
import subprocess,sys
from archive18 import files
from collections import Counter
def verify():
    reports={}
    for name,program in [('mimic1','train18.py'),('mimic2','train_more.py')]:
        base=RUN/name;cfg=load(base/'config.json')
        for key,h in cfg['hashes'].items():assert digest(ROOT/key)==h,(name,key)
        logs=[json.loads(x) for x in (base/'progress.jsonl').read_text().splitlines()]
        with np.load(base/'state.npz') as checkpoint:
            assert checkpoint['steps']==logs[-1]['steps'] and int(checkpoint['iteration'])==len(logs)
            assert np.array_equal(checkpoint['best'],np.load(base/'best.npy'))
            assert np.linalg.norm(checkpoint['best']-checkpoint['origin'])>1.e-6
        command=[sys.executable,'-B',str(HERE/program),'--id',name,'--generations','0','--resume']
        for k in ('batch','valid','interval','seed','sigma','pop'):command.extend(['--'+k,str(cfg[k])])
        proc=subprocess.run(command,check=True,capture_output=True)
        reports[name]=dict(steps=logs[-1]['steps'],validation=logs[-1]['valid_steps'],gens=len(logs),
                           best_gen=int(np.argmax([r['best_dev'] for r in logs]))+1,restore=proc.returncode==0)
    trace=load(EVAL/'reproduction.json')
    for h in trace:
        f=EVAL/f"traces/{h['seed']}_{h['method']}.npz"
        assert digest(f)==h['sha256']
        with np.load(f) as z:
            assert all(np.isfinite(z[k]).all() for k in ('qpos','qvel','ctrl','time','actuator_force','upper_reference','mimic_target','feet'))
            s=json.loads(str(z['scenario']));dt=z['time']
            assert np.array_equal(z['cue'],schedule(s))
            assert np.allclose(np.diff(dt),DT) and len(z['contact_offsets'])==len(dt)+1
            assert len(z['contact_geom'])==int(z['contact_offsets'][-1])
            assert z['terminated']!=z['truncated'] and len(z['reference'])==s['n']+1
            assert hashlib.sha256(z['qpos'].tobytes()+z['qvel'].tobytes()+z['ctrl'].tobytes()).hexdigest()==h['trajectory']
    reports['verified_replays']=len(trace)
    # Align the same rollout executed twice, with a different future command stream.
    spec=load(EVAL/'scenarios.json')['action'][1][1]
    altered=dict(spec,cues=[c for c in spec['cues'][:1]])
    a=perform('actor18',spec);b=perform('actor18',altered)
    cut=int(spec['cues'][1][0])+1
    assert np.array_equal(a.q[:cut],b.q[:cut]) and not np.array_equal(a.q[cut:],b.q[cut:])
    reports['causality_prefix_frames']=cut
    # Same environment and action labels as above, but use the uninstrumented historical controller.
    from sim17e import rollout as old
    y=old(spec,'policy17e','selected');ref=perform('p17e',spec)
    assert np.array_equal(y.q,ref.q) and np.array_equal(y.u,ref.u) and np.array_equal(y.ctrl,ref.ctrl)
    reports['baseline_check']=True
    rows=load(EVAL/'episodes.json')
    assert len(rows)==len(set((x['seed'],x['method']) for x in rows))==592
    assert len({x['seed'] for x in rows})==224
    csv=TRAIN/'p17e/run/eval/episodes.json'
    if csv.is_file():
        oldmap={x['seed']:x for x in load(csv) if x['model']=='selected' and x['terrain']=='flat'}
        std=[x for x in rows if x['method']=='p17e' and x['suite']=='walk']
        assert len(oldmap)==len(std)==152
        for r in std:
            for k in ('precise','alive','reason','error_cm','yaw_deg','n'):
                assert r[k]==oldmap[r['seed']][k],(r['seed'],k)
        reports['matched_previous']=len(std)
    for p in files():assert p.is_file(),p
    reports['model']=digest(ROOT/'ASTERIA/assets/unitree_g1/g1.xml')
    reports['policy']=digest(RUN/'chosen.npy')
    reports['physical_dt_s']=environment('flat').model.opt.timestep
    reports['control_dt_s']=DT
    reports['episodes']=len(rows)
    print(reports)
    return reports
if __name__=='__main__':
    results=verify()
    if '--record' in sys.argv:save(EVAL/'checks.json',results)
