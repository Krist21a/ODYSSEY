"""Integrity, reproducibility, causality, and timing of the locked release."""
from common110 import *
from assess110 import checkseal
from release110 import Controller
from diagnostics import assess,no_push
from archive110 import files
import subprocess

def check():
    checkseal()
    fileset={x.relative_to(ROOT).as_posix() for x in files()}
    for f in fileset: assert (ROOT/f).is_file(),f
    train=OUT/'capture'
    for f,sha in load(train/'config.json')['hashes'].items():
        assert digest(ROOT/f)==sha,f
        assert Path(f).as_posix() in fileset,f
    logs=[json.loads(x) for x in (train/'progress.jsonl').read_text().splitlines()]
    assert len(logs)==24 and logs[-1]['steps']==264825 and logs[-1]['valid_steps']==65709
    state=digest(train/'state.npz')
    subprocess.run([sys.executable,'-B',str(HOME/'fit110.py'),'--id','capture','--workers','1','--generations','0',
      '--batch','5','--pop','10','--sigma','.57','--valid','16','--interval','4','--resume'],check=True)
    assert state==digest(train/'state.npz')
    with np.load(train/'state.npz') as d:
        assert int(d['iteration'])==24 and np.linalg.norm(d['origin']-d['best'])>0
        assert np.array_equal(d['best'],np.load(train/'best.npy'))
        assert np.linalg.eigvalsh(d['C']).min()>0
    source=load(TEST/'reproduction.json')
    assert len(source)==38
    for a in source:
        path=TEST/'traces'/a['path']
        assert digest(path)==a['sha256']
        with np.load(path,allow_pickle=False) as z:
            assert hashlib.sha256(z['qpos'].tobytes()+z['qvel'].tobytes()+z['ctrl'].tobytes()).hexdigest()==a['hash']
            assert (z['contact_offsets'][-1]==len(z['contact_pos']) and
                    len(z['time'])==a['frames'] and bool(z['truncated'])!=bool(z['terminated']))
    print('Verified optimizer, checkpoint, archive entries and',len(source),'traces')
    rec=load(TEST/'bake_check.json')
    assert len(rec['table'])==18 and rec['maxerror']<1.e-5 and (TEST/'G1_P110.blend').stat().st_size>100000
    assert digest(HOME/'film/G1_P110.mp4')=='c77cdda8582c73f3c797a563ae5b9317ea996edd4def6d2fd0350d6ae86562be'
    assert (HOME/'film/replay.html').stat().st_size>5e6
    assert digest(HOME/'104_13.bvh')==load(HOME/'104_13.json')['raw_sha256']
    rows=load(TEST/'episodes.json')
    assert len(rows)==603 and sum(bool(x.get('twin_hash')) for x in rows)==507
    assert all(len(load(TEST/f'ablate_{k}.json'))==120 for k in ('fixed','prior'))
    j=5812209
    s=next(s for g,c,s in load(TEST/'specs.json') if s['seed']==j)
    # Retain all observations up to the decision, replace commands, cues and
    # future disturbance just after it. Planner has no access to these changes.
    t=s['pulses'][0][0]
    cut=t+16
    new=json.loads(encode(s))
    new['segments']=[[a,min(cut,b),v,w] for a,b,v,w in s['segments'] if a<cut]+[[cut,s['b'],.207,.222]]
    new['pulses'].append([cut+6,3.,42.])
    new['cues']=[[a,min(cut,b),v] for a,b,v in s['cues'] if a<cut]+[[cut,s['b'],5]]
    x=run('p110',s)
    y=run('p110',new)
    assert min(x.n,y.n)>cut and all(np.array_equal(getattr(x,k)[:cut+1],getattr(y,k)[:cut+1]) for k in ('q','u','ctrl'))
    assert np.any(x.ctrl[cut+1:cut+6]!=y.ctrl[cut+1:cut+6])
    o=run('p110',no_push(s))
    assert fingerprint(o)==fingerprint(run('p19',no_push(s)))
    result=assess(x,o)
    assert result['step_resumed']==result['same_cue_resumed']==1 and result['step_foot']=='right'
    times=[]
    def actor(p):
        a=Controller(); times.append(a.plan_ms);return a
    u=rollout(s,actor)
    assert fingerprint(u)==fingerprint(x)==next(r['hash'] for r in rows if r['seed']==j and r['family']=='p110')
    qa=dict(n_source=len(source),training_steps=logs[-1]['steps'],resume=True,scene_count=201,primary=len(rows),
         controls=507,ablations=240,matched_prefix=cut+1,action_policy_hash=fingerprint(u),
         standalone_example_ms=times[0],blender_frames=rec['nframes'],pose_error=rec['maxerror'],source=j)
    print('QA',qa)
    if '--save' in sys.argv:save(OUT/'quality.json',qa)
if __name__=='__main__':check()
