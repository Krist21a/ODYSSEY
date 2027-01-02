"""Read-only verification of training, locked statistical panels, causality, replay and media."""
from core111 import *
from eval111 import seal
from release111 import episode, Controller
from student111 import INIT
from distill111 import read_data,quality
from copy import deepcopy
import student111

def checks():
    f=seal()
    x,y,val,n,nv,ticks=read_data(R/'lessons.jsonl')
    f0=load(R/'fit.json')
    assert f0['sha256']==digest(R/'student.npz') and f0['teacher_data_sha']==digest(R/'lessons.jsonl')
    assert (len(x),n,nv,ticks)==(1780,1320,147,196192)
    history=load(R/'history.json')
    assert sum(rec['updates'] for rec in history)==26400==f0['updates']
    assert len(history)==5 and all(len(r['history'])==32 for r in history)
    net=student111.policy()
    a=quality(np.array([student111.select(v,net) for v in x[val]]),y[val])
    for k,v in a.items():np.testing.assert_allclose(v,f0['dev'][k],atol=1.e-10)
    with np.load(R/'coord/state.npz',allow_pickle=False) as z:
        assert (int(z['iteration']),int(z['steps']),int(z['valid_steps']))==(20,204136,52593)
        assert np.linalg.norm(z['best']-z['origin'])>.1
        assert np.linalg.eigvalsh(z['C']).min()>0
        np.testing.assert_array_equal(z['best'],np.load(R/'coord/best.npy'))
        rng=np.random.default_rng();rng.bit_generator.state=json.loads(str(z['rng']))
    assert f['selected']=='initial' and np.array_equal(Controller().params,INIT)
    plans=load(DEST/'specs.json'); ref=load(DEST/'episodes.json')
    maps={(r['seed'],r['family']):r for r in ref}
    variants=load(DEST/'variants.json');stress=load(DEST/'stress.json')
    assert (len(plans),len(maps),len(variants),len(stress))==(257,771,224,216)
    planned={z['seed'] for g,c,z in plans}
    fit={json.loads(v)['seed'] for v in (R/'lessons.jsonl').read_text().splitlines()}
    assert len(planned)==257 and not planned.intersection(fit)
    assert not planned.intersection(s['seed'] for _,s in load(R/'selection/examples.json'))
    for g,c,s in plans:
        key='twin_hash' if s['pulses'] else 'hash'
        assert len({maps[s['seed'],family][key] for family in NAMES})==1
    assert load(DEST/'summary.json')['checks']['unforced_calls']==0
    # The actually applied force changes only the subsequent observation. Change
    # later gesture as well and check for any policy anticipation, including state.
    seed=6812253
    s=next(s for g,c,s in plans if s['seed']==seed)
    baseline=episode('p111',s); twin=episode('p111',no_push(s))
    assert fingerprint(baseline)==maps[seed,'p111']['hash']
    assert fingerprint(twin)==maps[seed,'p111']['twin_hash']
    t=s['pulses'][0][0]
    np.testing.assert_array_equal(baseline.ctrl[:t+2],twin.ctrl[:t+2])
    np.testing.assert_array_equal(baseline.q[:t+1],twin.q[:t+1])
    assert np.any(baseline.ctrl[t+2:t+12]!=twin.ctrl[t+2:t+12])
    alt=deepcopy(s);j=alt['cues'][-1][0];alt['cues'][-1][-1]=4
    v=episode('p111',alt)
    for key in ('q','u','ctrl'):
        np.testing.assert_array_equal(getattr(v,key)[:j+1],getattr(baseline,key)[:j+1])
    assert np.any(v.ctrl[j+1:j+30]!=baseline.ctrl[j+1:j+30])
    info=assess(baseline,twin);assert info['same_cue_resumed'] and info['step_resumed']
    traces=load(DEST/'reproduction.json')
    assert len(traces)==34
    for rec in traces:
        path=DEST/'traces'/rec['path']
        assert digest(path)==rec['sha256']
        with np.load(path,allow_pickle=False) as z:
            h=hashlib.sha256(b''.join(z[k].tobytes() for k in ('qpos','qvel','ctrl'))).hexdigest()
            entry=maps[rec['seed'],rec['family']]
            assert h==rec['hash']==entry['twin_hash' if rec['twin'] else 'hash']
            assert len(z['qpos'])==1+rec['steps']
            for k in ('qpos','qvel','ctrl','load','feet','com','time'):assert np.isfinite(z[k]).all()
            np.testing.assert_allclose(np.diff(z['time']),DT,atol=1.e-7)
    speed=load(R/'speed.json')
    for name,arr in speed['trials'].items():
        assert len(arr)==(3 if name=='paced' else 12)
        assert sum(len(x['act']) for x in arr)==speed['overview'][name]['total_steps']
        assert sum(len(x['deadlines']) for x in arr)==speed['overview'][name]['deadline_misses']
    video=load(P/'film/video.json')
    assert video['frames']==video['decoded']==2051 and len(video['chapters'])==11
    assert digest(P/'film/G1_P111.mp4')==video['sha256']
    assert (P/'film/replay.html').stat().st_size>1000000
    b=load(DEST/'bake_check.json')
    assert b['maxerror']<1.e-5 and b['nframes']==2609 and (DEST/'G1_P111.blend').stat().st_size>1000000
    assert len(load(R/'keyboard.json'))==41 and len(load(R/'keyboard_paced.json'))==2
    sc=R/'sequence'; ad=R/'adaptive'
    d=load(sc/'design.json');f=load(ad/'lock.json')
    assert d['controller']==f['source']==digest(R/'final.npz')
    assert d['student']==f['student']==digest(R/'student.npz')
    assert d['script']==digest(P/'sequence111.py') and f['script']==digest(P/'adaptive111.py')
    assert d['scenario']==digest(sc/'specs.json') and f['test']==digest(ad/'specs.json')
    assert len(load(sc/'episodes.json'))==96 and len(load(ad/'episodes.json'))==348
    assert len(load(ad/'dev.json'))==140
    branches=[{s['seed'] for s in load(sc/'specs.json')},{s['seed'] for s in load(ad/'dev_specs.json')},{s['seed'] for k,s in load(ad/'specs.json')}]
    assert len(set.union(*branches))==24+28+116 and not set.union(*branches).intersection(planned|fit)
    manifest=load(P/'film/sequence/video.json')
    assert manifest['frames']==manifest['decoded']==1131 and len(manifest['chapters'])==3
    assert digest(P/'film/sequence/G1_Triple_Push.mp4')==manifest['sha256']
    ref={(r['seed'],r['family']):r for r in load(sc/'episodes.json')}
    clips=load(sc/'reproduction.json')
    assert len(clips)==9
    for rec in clips:
        assert digest(sc/'traces'/rec['path'])==rec['sha256'] and rec['hash']==ref[rec['seed'],rec['policy']]['hash']
    live=load(R/'multi_live.json')
    assert {r['arms'] for r in live}=={'full','adaptive','off'} and all(r['verified'] for r in live)
    print('PASS triple-push cases, 9 additional traces, adaptive profiles, trajectory hashes and second video.')
    print('PASS',len(seal()['hashes']),'frozen inputs, 1780 labels, 26400 optimizer updates, 20 CMA generations, causal prefixes,')
    print('257 paired controls, 771 results, 224 ablations, 216 transfer records, 41 keyboard tests, 34 exact traces, video and Blender.')
if __name__=='__main__':checks()
