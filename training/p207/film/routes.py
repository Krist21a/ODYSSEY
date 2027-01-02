"""Real-time paired supplementary experiments. Use --long or --match, optionally --check."""
from make import *
from p207.audit import replay as ra
from p207.audit.actor import audit as network
from p116.cabinet import build
RUN=O.parent/'run'
def getpath(long,seed):
    if long:return [TRACE/f'{seed}_{tag}.npz' for tag in ['P206','PPO']]
    k=read(RUN/'match_choice.json')['tag']
    return [RUN/'match_test'/f'{seed}_{tag}.npz' for tag in ('tempo0',k)]
def data(path):
    a=npz(path)
    neural=not path.stem.endswith('_P206')
    b=ra.replay(a,independent=neural)
    metrics,aux=ra.measures(b)
    n=len(a['time'])
    src=dict(path=path.relative_to(T).as_posix(),sha256=sha(path),case=b['case'],ticks=n,
        metrics=json.loads(json.dumps(metrics,default=ra.scalar)),policy=str(a['policy']))
    if neural:
        src['actor']=network(path,build(x=500.285,y=-.12).actuator_ctrlrange.copy())
        if src['policy']=='tempo0':
            w=npz(RUN/'frozen.npz');v=npz(RUN/'tempo0.npz')
            for j in ['W','B','bias','rate']:np.testing.assert_array_equal(w[j],v[j])
            src['equivalent_to_frozen']=sha(RUN/'frozen.npz')
    a.update(case=b['case'],r=metrics,src=src,cx=smooth(a['qpos'][:,0],12),cy=smooth(a['qpos'][:,1],12),
             power2=np.zeros((10*n,2),bool),grf=aux['grf'])
    print(path.name,'verified',metrics['cruise_mps'],metrics['step_cm'],metrics['cadence_spm'],metrics['goal_at_end_and_stable'],flush=True)
    return a

def mapfoot(d,x,a,k):
    y=740;mid=a['cx'][k];lat=a['cy'][k]
    def point(p):return (round(x+456+860*(p[0]-mid)),round(y-535*(p[1]-lat)))
    d.rectangle((x,y-143,x+911,y+143),fill='#102232')
    for i in range(round(mid*10)-6,round(mid*10)+7):
        px=point([i*.1,lat])[0]
        if x<px<x+911:d.line((px,y-141,px,y+141),fill=LINE)
    d.line((x+2,y,x+909,y),fill=LINE,width=2)
    start=max(k-55,0)
    for j,color in enumerate((BLUE,AMBER)):
        avg=a['feet'][start:k+1,j].mean(1)
        points=[point(f) for f in avg if abs(f[0]-mid)<.525 and abs(f[1]-lat)<.259]
        if len(points)>1:d.line(points,fill=color,width=3)
        p0,p1=[point(z.mean(0)) for z in np.split(a['feet'][k,j],2)]
        d.line((p0,p1),fill=color,width=14 if a['grf'][k,j]>20 else 4)
        for px,py in (p0,p1):d.ellipse((px-5,py-5,px+5,py+5),fill=FG)
        text(d,x+20,y+(-119 if j==0 else 119),['左','右'][j]+'脚   %.0f N'%a['grf'][k,j],21,color,True)
    pts=[point(p) for p in a['com'][start:k+1] if abs(p[0]-mid)<.525 and abs(p[1]-lat)<.259]
    if len(pts)>1:d.line(pts,fill=GREEN,width=3)
    if pts:
        px,py=pts[-1];d.ellipse((px-8,py-8,px+8,py+8),fill=GREEN)
    text(d,x+890,y-119,'竖线   10 cm',20,SUB,anc='rm')

def show(room,A,long,shot,f):
    k=shot['start_tick']+2*f
    close=shot['detail']
    c=A[0]['case']
    heading='20 m 长道  ·  全程' if long else '追加试验  ·  足迹复看' if close else '追加试验  ·  步幅与停靠'
    im,d=canvas(heading,f"原速   1.0×   /   种子 {c['seed']}",'P2.0.7   /   '+('DISTANCE' if long else 'STRIDE'))
    names=['P2.0.6 基线','P2.0.7 PPO＋蒸馏'] if long else ['P2.0.7 冻结版','P2.0.7 步频调整候选']
    for j,a in enumerate(A):
        n=len(a['time']);z=min(k,n-1);x=36+j*936
        r=a['r'];q=a['qpos'][z]
        text(d,x,129,names[j],27,[BLUE,GREEN][j],True)
        text(d,x+912,129,'前向   %.3f m     /     %.2f s'%(q[0],z*.02),23,FG,anc='rm')
        if k>=n:
            d.rectangle((x,164,x+911,887),fill='#112534')
            word,col=outcome(a)
            text(d,x+456,430,word,34,col,True,anc='mm')
            text(d,x+456,514,'末帧误差   %.1f cm     /     偏航   %+.1f°'%(r['final_error_cm'],r['final_yaw_deg']),23,FG,anc='mm')
            text(d,x+456,579,'已结束   %.2f s'%(z*.02),22,SUB,anc='mm')
        elif close:
            cam=angle(np.array([a['cx'][z]+.05,a['cy'][z],.20]),-110.,1.14,10.,30.)
            im.paste(room.get(a,z,cam,cabinet=False),(x,164))
            mapfoot(d,x,a,z)
        elif long:
            cam=angle(np.array([a['cx'][z]+.06,a['cy'][z],.68]),-101.,3.15,7.,31.)
            im.paste(room.get(a,z,cam,cabinet=False,marker=True),(x,164))
            d.line((x,820,x+912,820),fill=LINE,width=5)
            d.line((x,820,x+round(912*np.clip(q[0]/20.,0,1)),820),fill=[BLUE,GREEN][j],width=5)
            text(d,x,870,f'横向位置   {100*q[1]:+.1f} cm',22,FG)
            text(d,x+912,870,'指令   %.3f m/s'%c['request'],22,SUB,anc='rm')
        else:
            im.paste(body(room,a,z,True,True),(x,164))
            im.paste(body(room,a,z,False),(x,528))
        line='巡航   %.3f m/s      ·      脚距   %.1f cm      ·      %.0f 步/分'%(r['cruise_mps'],r['step_cm'],r['cadence_spm'])
        text(d,x+456,946,line,25,[BLUE,GREEN][j],True,anc='mm')
    note='原始回合连续播放，绿点标记质心和地面投影。终点结果要求最后一帧仍在位。' if long else (
      '重播同一回合。俯视图横向距离已压缩，粗线表示该脚承重超过 20 N，绿点为质心。' if close else
      '两侧目标相同，均由独立策略控制。实测巡航速度可能不同，画面未做时间拉伸。')
    bottom(d,note,'平地无柜    /    9.81 m/s²')
    return im
def render(long,seed,movie):
    paths=getpath(long,seed)
    with np.load(paths[0]) as z:room=Room({'case':json.loads(str(z['scenario']))},912,606 if long else 354)
    try:
        A=[data(p) for p in paths]
        for name in ['seed','request','g','mu','dist','right','side']:assert A[0]['case'][name]==A[1]['case'][name]
        assert A[0]['r']['reset_sha256']==A[1]['r']['reset_sha256']
        shots=[dict(start_tick=0,frames=max(lengths(A))+25,valid_frames=lengths(A),end_cards=True,columns=[0,1],detail=False)]
        if not long:
            length=min(213,(min(len(a['time']) for a in A)-95)//2)
            start=max(0,min(round(a['r']['stop_s']*50) for a in A)-2*length+25)
            assert start+2*(length-1)<min(len(a['time']) for a in A)
            shots.append(dict(start_tick=start,frames=length,columns=[0,1],detail=True))
        meta=dict(inputs=[a['src'] for a in A],shots=shots,dependencies={p.relative_to(T).as_posix():sha(p) for p in
                  [O/'make.py',O.parent/'audit/replay.py',O.parent/'audit/actor.py']},
                  note='Per-shot common tick start_tick + 2*frame, identical initial conditions. End cards use actual endpoint. The optional second shot replays the same underlying segment. Full 500 Hz normal loads averaged over each 20 ms interval.')
        out=Film(movie,meta,BOOK)
        for i,shot in enumerate(shots):
            for f in range(shot['frames']):
                im=show(room,A,long,shot,f)
                if f in (53,shot['frames']-63,shot['frames']-1):im.save(O/f'{movie.stem}_{i}_{f}.jpg',quality=95,subsampling=0)
                out.append(im)
        out.close()
    finally:room.close()
def verify_extra(movie):
    stem=BOOK/movie.stem
    m=read(stem.with_suffix('.json'))
    assert verify(movie,stem)==read(stem.with_suffix('.qc.json'))
    for p,v in m['dependencies'].items():assert sha(T/p)==v
    for a in m['inputs']:
        if 'actor' in a:assert sha(T/a['actor']['policy'])==a['actor']['weights']
    assert m['inputs'][0]['metrics']['reset_sha256']==m['inputs'][1]['metrics']['reset_sha256']
    print(movie.name,'verified',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--long',action='store_true')
    parser.add_argument('--match',action='store_true')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    assert args.long!=args.match
    dest=O/('Long.mp4' if args.long else 'Match.mp4')
    if args.check:verify_extra(dest)
    else:render(args.long,args.seed or (2177100 if args.long else 2178700),dest)
