"""Read-only validation of frozen P1.15 artifacts. Optional deterministic physics replay."""
from pathlib import Path
import sys,json,hashlib,subprocess
import numpy as np
BASE=Path(__file__).resolve().parent
RUN=BASE/'run'
EV=RUN/'eval'
MOV=BASE/'film'
RAW=BASE.parent/'p18/rawhuman'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def main(physics=False):
    for k,value in read(EV/'lock.json').items():
        path=EV/'specs.json' if k=='specs' else RUN/k
        assert value==sha(path),path
    all_rows=read(EV/'episodes.json')+read(EV/'approach.json')
    specs={s['seed']:s for _,_,s in read(EV/'specs.json')}
    specs.update({s['seed']:s for s in read(EV/'approach_specs.json')})
    lookup={(r['tag'],r['seed']):r for r in all_rows}
    assert len(lookup)==len(all_rows)==4*len(specs)==200
    extra=read(EV/'continuation/episodes.json')
    more={s['seed']:s for s in read(EV/'continuation/specs.json')}
    assert len(extra)==4*len(more)==24 and not set(specs).intersection(more)
    assert all(r['step_resumed'] is not None for r in extra)
    specs.update(more)
    baseline=read(BASE.parent/'p113/weight13/validation.json')['rows']
    previous={(r['id'],r['seed']):r['hash'] for r in baseline}
    pairs=read(EV/'baseline.json')
    assert len(pairs)==24 and all(r['hash']==previous[r['id'],r['seed']] for r in pairs)
    assert sha(RUN/'frozen.npz')==sha(RUN/'pilot_winner.npz')
    for prefix in ['pilot','advance']:
        dev=read(RUN/(prefix+'_dev.json'));log=read(RUN/(prefix+'.json'))
        with np.load(RUN/(prefix+'_winner.npz')) as win,np.load(RUN/(prefix+'.npz')) as model:
            assert win['teacher'].item()==model['teacher'].item()==sha(RUN/'teacher.npz')
            assert model['epoch']==win['epoch']==len(log)
            assert np.array_equal(model['mu'],log[-1]['mu']) and np.array_equal(model['sigma'],log[-1]['sigma'])
            assert np.array_equal(win['params'],dev['candidates'][dev['choice']])
            assert int(win['selection'])==dev['choice']==int(np.argmin(dev['loss']))
            for j,record in enumerate(log):
                assert np.array_equal(model['leaders'][j],record['options'][record['elite'][0]])
                assert not {r['seed'] for r in record['rows']}.intersection(specs)
    for source in (RUN/'teacher.json',EV/'heldout.json'):
        for rec in read(source)['clips']:
            assert sha(RAW/(rec['name']+'.npz'))==rec['sha256']
    count=0
    for r in all_rows+extra:
        if 'trace' not in r:
            assert r['alive']
            continue
        folder=EV/'continuation' if r['seed'] in more else EV
        with np.load(folder/'traces'/r['trace'],allow_pickle=False) as z:
            expected=specs[r['seed']]
            assert json.loads(z['scenario'].item())==expected
            f=hashlib.sha256()
            for k,n in [('qpos',36),('qvel',35),('ctrl',29)]:
                data=z[k]
                assert data.shape==(r['steps']+1,n) and np.isfinite(data).all()
                f.update(data.tobytes())
            assert f.hexdigest()==r['hash']
            assert np.allclose(np.diff(z['time']),.02)
            assert bool(z['terminated'])==bool(1-r['alive']) and z['reason'].item()==r['reason']
            assert z['act_ms'].size==r['steps'] and int((z['act_ms']>20).sum())==r['overtime']
            count+=1
    m=read(MOV/'shots.json');movie=MOV/'Gait115.mp4'
    assert sha(movie)==m['sha256'] and m['frames']==358 and m['fps']==25
    now=0
    for clip in m['clips']:
        assert clip['first']==now
        now+=clip['frames']
        assert sha(RAW/(clip['human']+'.npz'))==clip['human_sha256']
        assert np.allclose(clip['human_tick'],np.rint(120*np.arange(clip['frames'])/25))
        for tag,key in clip['sources'].items():
            r=lookup[tag,clip['seed']]
            assert r['hash']==key and r['n']>=clip['first_control_tick']+clip['step']*(clip['frames']-1)
    assert now==m['frames']
    import imageio_ffmpeg as ff
    frames=subprocess.check_output([ff.get_ffmpeg_exe(),'-v','error','-xerror','-threads','2','-i',str(movie),'-vf','scale=48:27','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    assert len(frames)==48*27*3*m['frames']
    print('verified',len(all_rows),'records',len(extra),'continuation records',count,'traces',now,'frames')
    if not physics:return
    from validation import verify,ground,rollout,CommandSource,Factory,factory,fingerprint
    verify()
    for tag,seed in [('p113',9581500),('transfer',9581500),('advance',9581518),('p115',9631500),('p115',9581535)]:
        s=specs[seed]
        with ground(s) as g:
            controller=factory(tag,g)
            r=rollout(s,Factory(CommandSource(controller,s)))
            assert fingerprint(r)==lookup[tag,seed]['hash']
            print('replayed',tag,seed,r.n,'fall' if r.fall else 'survived')
if __name__=='__main__':main('--physics' in sys.argv)
