"""Motion-template transfer and a separately labeled in-sample correction diagnosis."""
from pathlib import Path
import sys
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path[:0]=[str(T/'p204/film'),str(T)]
from studio import *
from p211.film import make as b
X=O.parent/'cross'
BOOK=O/'audit'
CASES=[('P205',2521501,'damping'),('P204',2510500,'normal')]
CROSS=O/'Transfer.mp4'
GUARD=O/'Guard.mp4'
def crossing():
    index=read(X/'trials.json')
    sources=read(X/'source.json')
    b.R=X/'records'
    groups=[]
    for gait,seed,condition in CASES:
        pair=b.load_pair(f'{seed}_{condition}')
        rec=next(r for r in sources if r['seed']==seed and r['gait']==gait)
        src=T/'p210/cross/traces'/f'{seed}_P204_normal_old.npz' if gait=='P204' else X/'source'/f'{seed}.npz'
        ref=X/'source'/f'{seed}.npy'
        assert sha(src)==rec['source'] and sha(ref)==rec['reference']
        with np.load(src) as z:
            assert json.loads(str(z['result']))['hash']==rec['hash']
            baseline=z['ctrl']
        for i,a in enumerate(pair):
            row=next(r for r in index if r['seed']==seed and r['tag']==b.VERSIONS[i] and r['condition']==condition)
            assert row['source']==rec['source'] and row['sha']==a['src']['sha256'] and row['gait']==gait
            assert np.isclose(row['peak'],a['src']['peak']) and np.isclose(row['impulse'],a['src']['impulse'])
            assert a['case']['seed']==seed and a['case']['condition']==condition
            k=round(a['r']['probe_start']*50)
            np.testing.assert_array_equal(a['ctrl'][:k+1],baseline[:k+1])
            if i:np.testing.assert_array_equal(np.load(ref),a['history_ref'])
            a['src'].update(gait=gait,template=src.relative_to(T).as_posix(),template_sha256=rec['source'],
                reference=ref.relative_to(T).as_posix(),reference_sha256=rec['reference'],verified_prefix=k+1)
        groups.append(pair)
    assert not groups[0][0]['r']['power'] and groups[0][1]['r']['success']
    assert all(a['r']['success'] for a in groups[1])
    assert groups[1][0]['peak'][-1]>57. and groups[1][1]['peak'][-1]<3.
    return groups

def diagnostic():
    # Both records are P211. The right-hand case uses a revised depth trim, identified in the manifest.
    pair=[]
    for i,name in enumerate(['failure_P211','guard_2521310']):
        p=O.parent/'run/film'/f'{name}.npz'
        a=trace(p);b.audit(a)
        r=a['r']
        assert 'ctrl2' in a and a['case']['seed']==2521310 and r['power']
        force=a['contacts2'][:,1]
        cm=a['compliance']
        yields=np.zeros(len(force));yields[np.rint(500*cm[:,0]).astype(int)]=cm[:,1]*1000.
        a.update(hit=float(np.flatnonzero(force>=.065)[0]*.002),power_t=float(np.flatnonzero(a['power2'][:,1])[0]*.002),
            decision=r['decision_t'],action=r['action'],peak=np.maximum.accumulate(force),impulse=.002*np.cumsum(force),
            trip=r['protect'][0][0] if r['protect'] else None,yield_max=np.maximum.accumulate(yields))
        a['src'].update(policy=str(a['policy']),version=name,reflex=True,fall=r['fall'],clear=r['clear'],stable=r['stable'],
            decision=a['decision'],action=a['action'],protect_s=a['trip'],power_t=a['power_t'],power=r['power'],
            trim_mm=r.get('trim_mm',0.),peak=float(a['peak'][-1]),impulse=float(a['impulse'][-1]),success=r['success'])
        pair.append(a)
    assert pair[0]['case']==pair[1]['case'] and pair[0]['src']['peak']>44. and pair[1]['src']['peak']<3.
    np.testing.assert_array_equal(pair[0]['ctrl2'][:int(pair[0]['decision']*500)],pair[1]['ctrl2'][:int(pair[0]['decision']*500)])
    return [pair]

def make(guard):
    first=T/'p211/run/film/failure_P211.npz' if guard else X/'records/2521501_damping_P210.npz'
    room=Room(trace(first),*b.SIZE)
    try:
        groups=diagnostic() if guard else crossing()
        movie=GUARD if guard else CROSS
        labels=['已知超限样例 · 调整按压深度'] if guard else ['P2.0.5 步态 · 强阻尼','P2.0.4 步态 · 常规柜']
        shots=[]
        for i,pair in enumerate(groups):
            assert all(a['case'][key]==groups[0][0]['case'][key] for a in pair for key in ('dist','side'))
            n=max(len(a['time']) for a in pair)
            bound=max(5,5*int(np.ceil(max(a['peak'][-1] for a in pair)/5)))
            shots.append(dict(title=labels[i],columns=[2*i,2*i+1],frames=(n-530)//2+23,start_tick=530,end_cards=True,scale_N=bound))
        refs=[O/'make.py']+([O.parent/'guard211.py'] if guard else [X/'source.json',X/'trials.json',X/'prepare.py',X/'cross.py'])
        out=Film(movie,dict(inputs=[a['src'] for pair in groups for a in pair],shots=shots,diagnosis_only=guard,
            note='50 Hz tick 530 + 2*f in each shot. Pair synchronized by simulation time. End cards only after the last recorded sample.',
            other_sources={p.relative_to(T).as_posix():sha(p) for p in refs}),BOOK)
        for i,(A,s) in enumerate(zip(groups,shots)):
            for f in range(s['frames']):
                k=s['start_tick']+2*f
                im=b.scene(A,[room,room],s,f)
                if guard:
                    d=ImageDraw.Draw(im)
                    for col,x in enumerate([36,974]):
                        d.rectangle((x,101,x+452,156),fill=BG)
                        text(d,x,128,['P2.1.1   /   冻结版','P2.1.1   /   深度修正'][col],27,[BLUE,GREEN][col],True)
                    d.rectangle((36,1011,1884,1072),fill=BG)
                    bottom(d,'两侧输入相同，右侧用试探后的负载调整前送量。纵轴 0–45 N，红线为 20 N。','已用于修正的诊断样例    /    2521310')
                if k in (604,644,668):im.save(O/f'{movie.stem}_{i}_{k}.jpg',quality=96,subsampling=0)
                out.append(im)
        out.close()
    finally:room.close()
if __name__=='__main__':
    if '--check' in sys.argv:
        for movie in [CROSS,GUARD]:
            info=read(BOOK/f'{movie.stem}.json')
            for key,v in info['other_sources'].items():assert sha(T/key)==v,key
            for a in info['inputs']:
                for key in ('template','reference'):
                    if key in a:assert sha(T/a[key])==a[key+'_sha256']
            assert verify(movie,BOOK/movie.stem)==read(BOOK/f'{movie.stem}.qc.json')
            print(movie.name,'verified')
    else:make('--guard' in sys.argv)
