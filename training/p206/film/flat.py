"""Matched flat-ground clips. Select specific seed pairs with --seeds after evaluations have finished."""
from make import *
from p20.arm.audit import origin
import argparse
MOVIE=O/'Distance.mp4'
def location(seed):
    return 'long' if seed>=2167100 else 'flat'
def load(seed,tag):
    p=R/location(seed)/f'{seed}_{tag}.npz'
    a=npz(p); c=json.loads(str(a['scenario']));r=json.loads(str(a['result']))
    assert c['flat'] and c['seed']==seed
    assert np.isfinite(a['ctrl']).all()
    assert len(a['qpos'])==len(a['ctrl'])==len(a['time'])
    np.testing.assert_allclose(a['time'],np.arange(len(a['time']))*.02,rtol=0.,atol=1.e-8)
    # Exact flat reset. The simulator disables fixture contacts and relocates the inert fixture.
    m,d,feet,_=origin(dict(c,dist=500.))
    for idx in range(m.ngeom):
        if m.geom(idx).name.startswith('cab_'):
            m.geom_contype[idx]=m.geom_conaffinity[idx]=0
            m.geom_rgba[idx,3]=0.
    states=np.empty_like(a['qpos']);v=np.empty((len(states),m.nv))
    for i,u in enumerate(a['ctrl']):
        if i:
            d.ctrl[:]=u
            mj.mj_step(m,d,nstep=10)
            mj.mj_fwdPosition(m,d)
        states[i]=d.qpos
        v[i]=d.qvel
    assert not d.warning.number.any()
    np.testing.assert_array_equal(states,a['qpos'])
    if 'qvel' in a:np.testing.assert_array_equal(v,a['qvel'])
    if 'power2' in a:assert not np.any(a['power2'])
    if 'contacts2' in a:assert not np.any(a['contacts2'])
    # Power is always absent on flat ground, but View reads this field before hiding the entire cabinet.
    if 'power2' not in a:a['power2']=np.zeros((10*len(states),2),bool)
    a.update(case=c,r=r,cx=smooth(states[:,0],12),src=dict(path=p.relative_to(T).as_posix(),sha256=sha(p),
        ticks=len(states),case=c,policy=tag,exact_replay=True,result={k:r.get(k) for k in
        ('success','arrival','stable','fall','travel','duration','step_cm','cadence','cruise','position_error','request')}))
    print(seed,tag,r['success'],r['fall'],r['cruise'],'states verified',flush=True)
    return a

def label(a):
    r=a['r']
    if r['fall']:return '触发跌倒判据',PINK
    if not r['arrival']:return '未通过对位',AMBER
    if not r['stable']:return '站稳未通过',PINK
    if r['success']:return '已停稳',GREEN
    return '未完成',AMBER

def scene(A,room,s,f):
    done=f>=s['motion']
    speed=A[0]['case']['seed']!=A[1]['case']['seed']
    note='原速   1.0×    /    独立工况' if speed else '原速   1.0×    /    种子 %d'%A[0]['case']['seed']
    im,d=canvas(s['title'],note,'P2.0.6    /    RANGE')
    for i,(a,x) in enumerate(zip(A,[36,972])):
        r=a['r']
        k=s['starts'][i]+2*min(s['motion']-1,f)
        t=k*.02
        q=a['qpos'][k]
        name=('P2.0.6    /    %.3f m/s    ·    %d'%(a['case']['request'],a['case']['seed'])) if speed else LABEL[i]
        text(d,x,128,name,27,COLOR[i],True)
        text(d,x+912,128,'回合时刻    %.2f s'%t,23,SUB,anc='rm')
        if done:
            word,c=label(a)
            d.rectangle((x,164,x+911,749),fill='#112435')
            text(d,x+456,402,word,36,c,True,anc='mm')
            text(d,x+456,488,'终止时刻   %.2f s     /     前向位置   %.2f m'%(t,q[0]),25,FG,anc='mm')
        else:
            # Fixed horizontal scale, smooth horizontal translation only. Follow Y to keep drifting trials in frame.
            aim=np.array([a['cx'][k]+.06,a['cy'][k],.68])
            cam=angle(aim,-103.,3.23,7.,31.)
            im.paste(room.get(a,k,cam,cabinet=False),(x,164))
        text(d,x,792,'前向位置   %.2f m'%q[0],24,FG)
        text(d,x+912,792,'横向位置   %+.1f cm'%(q[1]*100),24,FG,anc='rm')
        d.line((x,846,x+912,846),fill=LINE,width=5)
        d.line((x,846,x+round(912*np.clip(q[0]/a['case']['dist'],0.,1.)),846),fill=COLOR[i],width=5)
        text(d,x,921,'巡航   %.3f m/s'%r['cruise'],25,COLOR[i],True)
        text(d,x+456,921,'脚距   %.1f cm'%r['step_cm'],24,FG,anc='mm')
        text(d,x+912,921,'步频   %.0f 步/分'%r['cadence'],24,FG,anc='rm')
    note='按两侧各自回合终点对齐。不同起点时刻已标注，画面保留终止姿态。' if s['terminal'] else '从同一回合时刻开始。巡航指标统计整段有效巡航，并非单帧速度。'
    bottom(d,note,'平地无柜    /    9.81 m/s²')
    return im

def run(seeds,speed,examples):
    p=R/location(seeds[0])/f'{seeds[0]}_P205.npz'
    with np.load(p) as z:room=Room({'case':json.loads(str(z['scenario']))},912,586)
    try:
        groups=[]
        for seed in seeds:
            A=[load(seed,tag) for tag in ['P205','P206']]
            for key in ('seed','dist','side','mu','g','right','request'):assert A[0]['case'].get(key)==A[1]['case'].get(key)
            np.testing.assert_array_equal(A[0]['qpos'][0],A[1]['qpos'][0])
            for a in A:a['cy']=smooth(a['qpos'][:,1],13)
            groups.append(A)
        for ids in (examples,speed):
            if not ids:continue
            fast=[load(seed,'P206') for seed in ids]
            for a in fast:a['cy']=smooth(a['qpos'][:,1],13)
            groups.append(fast)
        plan=[]
        for i,A in enumerate(groups):
            c=A[0]['case'];n=min(len(a['time']) for a in A)
            title='%g m   /   指令 %.3f m/s'%(c['dist'],c['request'])
            if A[0]['case']['seed']!=A[1]['case']['seed']:
                title='20 m 个例 · 不同种子' if c['dist']==20. else '高速指令 · 不同种子'
            if i==0 and n>385:
                count=110
                first=max(55,(n-2*count)//3)
                plan.append(dict(start_tick=first,starts=[first,first],columns=[0,1],frames=count,motion=count,terminal=False,title='巡航 · '+title))
            frames=min((n+1)//2,143 if len(groups)>2 else 190)
            starts=[len(a['time'])-1-2*(frames-1) for a in A]
            plan.append(dict(start_tick=min(starts),starts=starts,columns=[i*2,i*2+1],frames=frames+25,motion=frames,terminal=True,end_cards=True,title='回合末段 · '+title))
        out=Film(MOVIE,dict(inputs=[a['src'] for A in groups for a in A],shots=plan,
            code={p.relative_to(T).as_posix():sha(p) for p in [O/'make.py',O.parent/'control206.py',T/'p20/arm/audit.py']},
            note='Column starts[i] + 2*f for motion frames. Terminal cuts are synchronized by endpoint and include the original final pose. End cards are shown for 25 frames. Flat world without fixture contact or appearance. Selected examples, not success-rate estimates.'),BOOK)
        for i,s in enumerate(plan):
            for f in range(s['frames']):
                im=scene(groups[s['columns'][0]//2],room,s,f)
                if f in [s['motion']//2,s['motion']-1]:im.save(O/f'Distance_{i}_{f}.jpg',quality=96,subsampling=0)
                out.append(im)
        out.close()
    finally:room.close()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+')
    parser.add_argument('--speed',type=int,nargs=2)
    parser.add_argument('--examples',type=int,nargs=2)
    parser.add_argument('--check',action='store_true')
    a=parser.parse_args()
    if a.check:
        m=read(BOOK/'Distance.json')
        assert verify(MOVIE,BOOK/'Distance')==read(BOOK/'Distance.qc.json')
        for k,v in m['code'].items():assert sha(T/k)==v
        for s in m['shots']:
            if s['terminal']:
                for idx,k in zip(s['columns'],s['starts']):assert k+2*(s['motion']-1)==m['inputs'][idx]['ticks']-1
        print('Distance.mp4 verified')
    else:
        assert a.seeds
        run(a.seeds,a.speed,a.examples)
