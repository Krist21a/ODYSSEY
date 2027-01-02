"""Independent post-fix confirmation, plus a regression replay on the earlier panel."""
from evaluate19 import *
from protect19 import BASE
def unseen():
    for j in range(48):
        seed=4776100+j
        rng=np.random.default_rng(seed+233)
        v=float(rng.uniform(.163,.263));n=int(rng.integers(172,229))
        w=float(rng.uniform(.155,.263))*(-1 if j%2 else 1) if j%4<2 else 0.
        kind=['walk_push','brake_push','move_and_reach'][j//16]
        t=25+n+int(rng.integers(-7,10)) if j//16==1 else int(rng.integers(65,n-22))
        pulse=[(t,float(rng.uniform(3.8,8.8 if j<16 else 7.61)),float(rng.uniform(-180.,180.)))]
        s=motion(seed,[(n,v,w)],pulse,float(rng.uniform(.402,.82)),25,101)
        if j>=32:
            a,b,c=[int(x) for x in rng.permutation(np.arange(1,8))[:3]]
            s['cues']=[[33,100,a],[100,168,b],[168,s['b']+5,c]]
        yield 'challenge',kind,s
    for j in range(24):
        seed=4792100+j;rng=np.random.default_rng(seed+725)
        w=float(rng.uniform(.159,.259))*(-1 if j%2 else 1)
        seg=[(int(rng.integers(84,115)),.204,w),
             (int(rng.integers(72,102)),.272,0. if j%3 else w*.8),
             (int(rng.integers(76,102)),0.,0.),
             (int(rng.integers(133,169)),.193,-w)]
        s=motion(seed,seg,mu=float(rng.uniform(.415,.80)),start=29,stop=105)
        t=int(rng.integers(33,58));cues=[]
        for c in rng.permutation(np.arange(1,8)):
            end=min(t+int(rng.integers(53,91)),s['b']+9)
            if end-t<18:break
            cues.append([t,end,int(c)]);t=end
        s['cues']=cues
        yield 'newchain','multi',s
    for j in range(16):
        seed=4781800+j;rng=np.random.default_rng(seed+501)
        v=[.18,.225,.265,.29][j%4]
        s=motion(seed,[(int(rng.integers(239,292)),v,0.)],mu=float(rng.uniform(.412,.81)),start=29,stop=105)
        yield 'newlevel','straight',s
def special(job):
    if job[3]!='ungated':return run(job)
    group,cat,s,_=job
    r=rollout(s,'stride',BASE)
    return dict(human_score(r),**support(r),**hand_stats(r),family='p18',suite=group,category=cat,hash=fingerprint(r))
def confirm(workers):
    assert digest(RUN/'final.npz')==load(RUN/'safety/choice.json')['sha256']
    prev=load(RUN/'versionA/episodes.json')
    old={x['seed']:x for x in prev if x['family']=='p18'}
    earlier=list(tests());new=list(unseen());specs=earlier+new
    assert len(specs)==376 and len({s['seed'] for _,_,s in specs})==376
    assert len(old)==288
    save(EVAL/'specs.json',specs)
    tasks=[(g,c,s,'p19') for g,c,s in earlier]
    tasks.extend((g,c,s,v) for g,c,s in new for v in ('p18','p19'))
    tasks.extend((g,c,s,'ungated') for g,c,s in new if g=='challenge')
    rows=[];u=[];start=time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for i,x in enumerate(pool.map(special,tasks)):
            if i<288:rows.append(old[x['seed']])
            if tasks[i][3]=='ungated':u.append(x)
            else:rows.append(x)
            if (i+1)%60==0:print(i+1,round(time.perf_counter()-start,1),'s',flush=True)
    assert len(rows)==752 and len(u)==48
    save(EVAL/'episodes.json',rows)
    with (EVAL/'episodes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        w.writeheader();w.writerows(rows)
    save(EVAL/'ungated.json',[dict(x,family='strideA') for x in u])
    safety=compare(u+[r for r in rows if r['suite']=='challenge' and r['family']=='p19'])
    save(EVAL/'protection.json',safety)
    report={}
    for group in dict.fromkeys(x['suite'] for x in rows):
        subset=[r for r in rows if r['suite']==group]
        stats=compare(subset)
        stats['groups']={k:compare([r for r in subset if r['category']==k]) for k in sorted({r['category'] for r in subset})}
        report[group]=stats
        print(group,stats['n'],[(stats[k]['alive'],stats[k]['precise']) for k in ['old','new']],
              [[round(stats['paired'][f][k],2) for k in ('old','new')] for f in ('advance_cm','cadence','com_transfer_cm','path_mean_cm','switch_jerk') if f in stats['paired']])
    save(EVAL/'scores.json',report)
    print('Protection',safety['old']['alive'],safety['new']['alive'])
if __name__=='__main__':confirm(int(sys.argv[1]) if len(sys.argv)>1 else 10)
