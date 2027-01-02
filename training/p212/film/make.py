"""Same-seed, same observation clock, fixed-rate vs adaptive probing. No force sensor input."""
from pathlib import Path
import sys, argparse
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path[:0]=[str(T/'p204/film'),str(T)]
from studio import *
from p211.film import make as b
ROOT=O.parent/'run/film'
BOOK=O/'audit'
MAIN=O/'Probe.mp4'
EDGE=O/'Boundary.mp4'
TAGS=['normal','locked','ood']
METHODS=['fixed','active']
STAGE=dict(probe='再试探',unload='退让',advance='推进')
ACTION=dict(press='常规按压',slow='高阻按压',deep='深按',medium='中等按压',reject='撤手')
def data(label,method):
    p=ROOT/f'{label}_{method}.npz'
    a=trace(p)
    r=a['r']
    assert r['method']==method and 'ctrl2' in a and 'force_pred' in a
    b.audit(a)
    f=a['contacts2'][:,1]
    obs=a['obs_time']
    ix=np.rint(obs*500).astype(int)
    np.testing.assert_allclose(obs,ix*.002,atol=1.e-8,rtol=0)
    assert len(obs)==len(a['force_pred']) and np.all(np.diff(ix)==1)
    pred=np.full_like(f,np.nan)
    pred[ix]=a['force_pred']
    assert np.isfinite(pred[ix]).all()
    assert np.isclose(np.max(f),r['peak']) and np.isclose(f.sum()*.002,r['impulse'])
    trigger=r.get('protect',[])
    a.update(decision=r['decision_t'],first=r['first_t'],action=r['action'],stage=r['stage'],
        peak=np.maximum.accumulate(f),impulse=.002*np.cumsum(f),est=pred,method=method,
        trip=trigger[0][0] if trigger else None)
    brake=r.get('braking_tick')
    a['brake']=None if brake is None else a['first']+.02*(brake+1)
    a['src'].update(policy=str(a['policy']),arm=method,trial=label,obs_first=int(ix[0]),obs_last=int(ix[-1]),brake_s=a['brake'],
        power=r['power'],clear=r['clear'],stable=r['stable'],fall=r['fall'],safe=r['safe'],success=r['success'],
        peak=r['peak'],impulse=r['impulse'],first=a['first'],decision=a['decision'],stage=a['stage'],action=a['action'],
        trip_s=a['trip'],probe_start=r['probe_start'],rate=r['rate'],power_t=r['power_t'])
    print(label,method,'verified',a['case']['seed'],a['stage'],a['action'],round(r['peak'],2),round(r['impulse'],3),flush=True)
    return a
def pair(tag):
    A=[data(tag,m) for m in METHODS]
    x,y=A
    assert x['case']==y['case']
    assert abs(x['first']-y['first'])<1.e-7 and abs(x['decision']-y['decision'])<1.e-7
    j=round(x['first']*500)
    np.testing.assert_array_equal(x['ctrl2'][:j+1],y['ctrl2'][:j+1])
    np.testing.assert_array_equal(x['qpos'][:j//10+1],y['qpos'][:j//10+1])
    return A

def chart(d,x,a,j,lim):
    # Only use the prefix observed by the cursor. The estimate line is absent outside its stored window.
    y=816;h=113;w=908
    i0=5750;i1=8250
    for sec in range(6):
        xx=round(x+sec*w/5.)
        d.line((xx,y-3,xx,y+h),fill=LINE)
        text(d,xx,y+h+26,'%.1f'%(sec+11.5),19,SUB,num=True,anc='lm' if sec==0 else 'rm' if sec==5 else 'mm')
    for v in [0,.5,1.]:
        yy=round(y+h*v)
        d.line((x,yy,x+w,yy),fill=LINE)
    if j<i0:return
    until=min(i1,j)
    idx=np.arange(i0,until+1)
    if lim>=20:
        yy=round(y+h*(1.-20/lim))
        for dx in range(0,w,18):d.line((x+dx,yy,x+dx+9,yy),fill=PINK,width=1)
    for color,vec in [(AMBER,a['contacts2'][:,1]),(BLUE,a['est'])]:
        ids=idx[np.isfinite(vec[idx])]
        if len(ids)<2:continue
        xs=np.rint(x+w*(ids-i0)/(i1-i0))
        ys=np.rint(y+h*(1.-np.maximum(vec[ids],0.)/lim))
        d.line(list(zip(xs.tolist(),ys.tolist())),fill=color,width=3 if color==AMBER else 2,joint='curve')
    for when,color in [(a['first'],SUB),(a['decision'],GREEN)]:
        if when<=j*.002+1.e-8:
            p=x+round(w*(500*when-i0)/(i1-i0))
            if x<=p<=x+w:d.line((p,y-8,p,y+h+3),fill=color,width=2)
def camera(a,k):
    c=a['case']
    t=k*.02
    zoom=ease((t-9.95)/1.1)*(1.-ease((t-a['decision']-1.25)/1.24))
    far=np.array([a['cx'][k]+.14,0.,.695]);close=np.array([c['dist']+.236,c['side']-.14,.991])
    return angle(far+(close-far)*zoom,-110-21*zoom,3.12-1.77*zoom,6.7,31.-6*zoom)

def state(a,k):
    t=k*.02
    if k>=len(a['time'])-1:return b.outcome(a)
    if a['trip'] is not None and t>=a['trip']-1e-7:return ('保护卸力'+(' · 已复电' if a['power2'][k*10,1] else ''),AMBER)
    if a['power2'][k*10,1]:return ('已复电',GREEN)
    if t>=a['decision']-1.e-7:return (ACTION.get(a['action'],a['action']),AMBER)
    if a['brake'] is not None and t>=a['brake']-1.e-7:return ('反向退让',AMBER)
    if t>=a['first']-1.e-7:return ('匀速试探' if a['method']=='fixed' else STAGE.get(a['stage'],a['stage']),BLUE)
    if t>=a['r']['probe_start']-1.e-7:return ('共同试探',FG)
    return ('已开门' if a['power2'][k*10,0] else '未通电',SUB)

def frame(room,A,s,f):
    k=s['start_tick']+2*f
    im,d=canvas(s['title'],'原速   1.0×    /    %.2f s'%(k*.02),'P2.1.2    /    PROBE')
    for i,(x,a) in enumerate(zip([36,974],A)):
        n=len(a['time'])-1
        q=min(k,n);j=q*10;t=q*.02
        tag,c=state(a,q)
        if a['peak'][j]>20. or a['impulse'][j]>2.5:tag+='  /  超限';c=PINK
        text(d,x,128,['固定试探','主动试探'][i],27,[BLUE,GREEN][i],True)
        text(d,x+912,128,tag,24,c,True,anc='rm')
        if k>n:
            d.rectangle((x,164,x+911,662),fill='#122738')
            text(d,x+456,377,tag,36,c,True,anc='mm')
            text(d,x+456,455,'回合结束   %.2f s'%t,24,SUB,anc='mm')
        else:im.paste(room.get(a,k,camera(a,k)),(x,164))
        for idx,(event,label) in enumerate([(a['first'],'窗口切换'),(a['decision'],'动作决策')]):
            since=t>=event-1.e-7
            color=FG if since else DIM
            word=('维持速率' if i==0 else STAGE.get(a['stage'],a['stage'])) if not idx else ACTION.get(a['action'],a['action'])
            text(d,x+idx*460,703,label+'    '+(f'{event:.2f} s   {word}' if since else '—'),21,color,True)
        text(d,x,762,'峰值   %.2f N'%a['peak'][j],24,AMBER,True)
        text(d,x+456,762,'冲量   %.3f N·s'%a['impulse'][j],23,FG,anc='mm')
        text(d,x+912,762,'杆角   %.3f rad'%max(0.,a['device2'][j,1]),23,FG,anc='rm')
        chart(d,x,a,j,s['limit'])
    bottom(d,'橙线为仿真接触力，蓝线为本体估计。纵轴 0–%d N。灰、绿竖线分别标记窗口切换和动作决策。'%s['limit'],
        '同一初态    /    种子 '+str(A[0]['case']['seed']))
    return im

def render(labels,movie):
    ref=trace(ROOT/f'{labels[0]}_fixed.npz')
    room=Room(ref,912,498)
    try:
        groups=[pair(tag) for tag in labels]
        assert all(a['case'][key]==ref['case'][key] for A in groups for a in A for key in ('dist','side'))
        plan=[]
        for i,A in enumerate(groups):
            limit=max(5,int(5*np.ceil(max(max(a['peak'][-1],np.nanmax(a['est'])) for a in A)/5)))
            start=510
            n=max(len(a['time']) for a in A)
            plan.append(dict(start_tick=start,frames=(n-start)//2+22,columns=[2*i,2*i+1],end_cards=True,
                title=b.WORDS[A[0]['case']['condition']]+' · 接触与辨识',limit=limit))
        out=Film(movie,dict(inputs=[a['src'] for A in groups for a in A],shots=plan,
            sources={p.relative_to(T).as_posix():sha(p) for p in [T/'p211/film/make.py',O.parent/'trial212.py',O.parent/'learn212.py']},
            note='Same 50 Hz control-state tick = start_tick + 2*f per pair. 500 Hz observation times map force estimates, without extrapolating missing intervals. Physics states verified by replaying all ctrl2. Charts use 11.5-16.5 seconds.'),BOOK)
        for i,(s,A) in enumerate(zip(plan,groups)):
            for f in range(s['frames']):
                im=frame(room,A,s,f)
                if f in (50,86,111,153):im.save(O/f'{movie.stem}_{i}_{f}.jpg',quality=96,subsampling=0)
                out.append(im)
        out.close()
    finally:room.close()

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--edge',nargs='+')
    arg.add_argument('--check',action='store_true')
    args=arg.parse_args()
    if args.check:
        for p in [MAIN,EDGE]:
            if p==EDGE and not p.exists():continue
            data=read(BOOK/f'{p.stem}.json')
            for file,key in data['sources'].items():assert sha(T/file)==key
            assert verify(p,BOOK/p.stem)==read(BOOK/f'{p.stem}.qc.json')
            print(p.name,'verified')
    elif args.edge:render(args.edge,EDGE)
    else:render(TAGS,MAIN)
