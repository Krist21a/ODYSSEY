"""Select on training and development panels, then commit to independent scenarios."""
from common110 import *
from tasks110 import panel
def protocols():
    for i in range(16):
        seed=5779100+i;rng=np.random.default_rng(seed+1421)
        v=[.18,.225,.265,.29][i%4]
        yield 'straight','free',motion(seed,[(int(rng.integers(240,292)),v,0.)],mu=rng.uniform(.412,.81),start=29,stop=105)
    for i in range(16):
        seed=5782200+i;rng=np.random.default_rng(seed+969)
        w=float(rng.uniform(.159,.259))*(-1 if i%2 else 1)
        seg=[(int(rng.integers(85,115)),.204,w),(int(rng.integers(72,102)),.272,0.),
             (int(rng.integers(76,102)),0.,0.),(int(rng.integers(135,166)),.193,-w)]
        s=motion(seed,seg,mu=float(rng.uniform(.415,.80)),start=29,stop=105)
        t=39;cues=[]
        for c in rng.permutation(np.arange(1,8)):
            end=min(t+int(rng.integers(55,86)),s['b']+9)
            if end-t<18:break
            cues.append([t,end,int(c)]);t=end
        s['cues']=cues
        yield 'chain','rejoin',s
    yield 'example','P19',old(2884501)
    for label,s in panel(5812200,120):yield 'new',label,s
    for g,c,s in history():
        if g=='challenge':yield 'challenge',c,s
def freeze():
    group=OUT/'panelA'
    stats={}
    for method in ('p18','p19','foot','reactive','repeat','initial'):
        rows=load(group/(method+'.json'))
        assert len(rows)==36 and all(row['seed']==5410000+i for i,row in enumerate(rows))
        stats[method]=dict(alive=sum(r['alive'] for r in rows),precise=sum(r['precise'] for r in rows),
                           done=sum(r['done'] for r in rows),score=np.mean([r['score'] for r in rows]))
    method=max(('initial','repeat','reactive','foot'),key=lambda k:tuple(stats[k][x] for x in ('alive','precise','score')))
    print(stats)
    assert method in ('initial','repeat')
    z=np.load(group/'coefficients.npy')
    assert np.array_equal(z,np.load(OUT/'capture/best.npy'))
    specs=list(protocols());assert len(specs)==len({s['seed'] for g,c,s in specs})==201
    assert not (OUT/'final.npz').exists()
    np.savez(OUT/'final.npz',method=method,weights=z)
    save(TEST/'specs.json',specs)
    files=[HOME/f for f in ('lock110.py','common110.py','tasks110.py','landing110.py','observer110.py','release110.py',
           'preview110.py','diagnostics/paired.py','run/final.npz','run/eval/specs.json','run/capture/best.npy','run/capture/state.npz','assess110.py')]
    hashes={f.relative_to(HOME).as_posix():digest(f) for f in files}
    save(OUT/'lock.json',dict(selection=method,stats=stats,hashes=hashes))
    print('locked',method,len(specs),hashes['run/final.npz'])
if __name__=='__main__':freeze()
