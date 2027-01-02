"""Unknown-load cabinet rollouts, real-time, synchronized by the original simulation clock."""
from pathlib import Path
import argparse,sys
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parents[1]/'p204/film'))
from studio import *
from p20.arm.audit import origin
from p116.cabinet import Monitor
R=O.parent/'run/film'
BOOK=O/'audit'
MOVIE=O/'LoadTest.mp4'
FAIL=O/'Failure.mp4'
TAGS=['normal','tight','locked']
LABELS=['常规','偏紧','机械锁死']
METHODS=['active','passive']
CAPTIONS=['主动试探','被动反馈']
ACTION={'reject':'撤手','press':'常规按压','medium':'加深 7 mm','slow':'加深 9 mm','deep':'加深 14 mm'}
XS=[36,660,1284]

def audit(a):
    c=a['case']
    m,d,_,_=origin(c)
    if not c['locked'] and 'damping' in c:
        m.dof_damping[-1]=c['damping']*.020
        m.dof_frictionloss[-1]=c['friction']*.006
        mj.mj_forward(m,d)
    monitor=Monitor(m)
    s=np.zeros((len(a['time2']),6))
    q=np.zeros_like(a['qpos'])
    v=np.zeros_like(a['qvel'])
    for i,u in enumerate(a['ctrl']):
        if i:
            d.ctrl[:]=u
            for j in range(i*10-9,i*10+1):
                mj.mj_step(m,d)
                monitor.step(d)
                s[j]=[monitor.fd,monitor.fl,monitor.door,monitor.lever,monitor.opened,monitor.power]
            mj.mj_fwdPosition(m,d)
        q[i]=d.qpos
        v[i]=d.qvel
    assert not d.warning.number.any()
    for key,rec in [('qpos',q),('qvel',v),('contacts2',s[:,:2]),('device2',s[:,2:4]),('power2',s[:,4:])]:
        np.testing.assert_array_equal(a[key],rec,err_msg=key)
    a['src'].update(exact_replay=True,physics_step=.002)

def load(tag,method,preview=False):
    p=(O.parent/'run'/('lock.npz' if tag=='locked' else 'normal.npz')) if preview else R/f'{tag}_{method}.npz'
    a=trace(p)
    r=a['r']
    a['method']=r.get('method','P203' if 'P2.0.3' in str(a.get('policy','')) else method)
    a['tag']=tag
    if not preview:audit(a)
    f=a['contacts2'][:,1]
    power=np.flatnonzero(a['power2'][:,1])
    hits=np.flatnonzero(f>.065)
    dt=float(a.get('decision_t',np.nan))
    # Legacy export supplies touch time in the decision field. No classifier ran.
    if a['method']=='P203':dt=np.nan
    action=str(a.get('action',''))
    a.update(hit=float(hits[0]*.002) if hits.size else None,peak=np.maximum.accumulate(f),
        power_t=float(power[0]*.002) if power.size else None,act=action,dt=dt if np.isfinite(dt) and dt>0 else None,
        impulse=np.cumsum(f)*.002)
    a['src'].update(tag=tag,method=a['method'],policy=str(a.get('policy','')),action=action,decision_time=a['dt'],power_time=a['power_t'],
        stage=r.get('stage'),prob=r.get('prob'),safe=r.get('safe'),
        success=bool(r['success']),stable=bool(r['stable']),clear=bool(r.get('clear',r.get('cleared'))),fall=bool(r['fall']),
        impulse=float(a['impulse'][-1]),peak=float(a['peak'][-1]),duration=float(a['time'][-1]))
    if tag in TAGS:assert bool(a['case']['locked'])==(tag=='locked')
    if not preview and tag in TAGS:
        assert a['method']==method and a['case']['condition']==tag
        assert a['act']==r['action'] and a['dt']==r['decision_t']
        assert abs(a['src']['peak']-r['peak'])<1.e-8
        assert abs(a['src']['impulse']-r['impulse'])<1.e-8
    return a

def result(a):
    r=a['src']
    if r['fall']:return ('跌倒',PINK)
    if not r['clear'] or not r['stable']:return ('撤手或站稳未通过',PINK)
    if a['power_t'] is not None:return ('复电并站稳',GREEN)
    if a['act']=='reject' and a['case']['locked'] and r.get('safe'):return ('保护撤手 · 站稳',AMBER)
    if a['act']=='reject':return ('撤手 · 未复电',AMBER)
    if a['case']['locked'] and r['peak']>20.:return ('锁死 · 峰值超限',PINK)
    return ('未复电',PINK)

def event(a,k,final):
    if final:return result(a)
    j=k*10
    t=k*.02
    if a['power2'][j,1]:return ('已复电',GREEN)
    if a['dt'] is not None and t+1.e-7>=a['dt']:
        return ('选择'+ACTION.get(a['act'],a['act']),AMBER)
    if a['dt'] is not None and t>=a['r'].get('probe_start',np.inf):return ('采集响应',BLUE)
    if a['hit'] is not None and t>=a['hit']:return ('已触杆',BLUE)
    if a['power2'][j,0]:return ('已开门',FG)
    return ('未通电',SUB)

def camera(a,k,compact=False):
    c=a['case']
    t=k*.02
    x=c['dist']+.285
    y=c['side']-.120
    far=np.array([a['cx'][k]+.15,.0,.70])
    near=np.array([x-.038,y-.018,.974])
    zoom=ease((t-6.60)/1.65)*(1.-ease((t-13.15)/1.55))
    if compact:zoom=1.-ease((t-13.6)/1.45)
    return angle(far+(near-far)*zoom,-109-24*zoom,3.12-1.76*zoom,7.,31.-(7. if not compact else 10.)*zoom)

def panel(a,room,tick,w,h,compact):
    n=len(a['time'])-1
    if tick<=n:
        return room.get(a,tick,camera(a,tick,compact))
    card=Image.new('RGB',(w,h),'#142535')
    d=ImageDraw.Draw(card)
    s,c=result(a)
    text(d,w//2,h//2-26,s,30,c,True,anc='mm')
    text(d,w//2,h//2+25,'回合结束  %.2f s'%a['time'][-1],24,SUB,anc='mm')
    return card

def detail(a,k,im,d,x,top,w,scale):
    n=len(a['time'])-1
    j=min(k,n)*10
    v=max(0.,a['device2'][j,1])
    text(d,x,top,'杆角   %.3f rad'%v,24,FG)
    text(d,x+w,top,'峰值   %.2f N'%a['peak'][j],24,AMBER,True,anc='rm')
    # Preserve narrow 2 ms contact peaks over an identical time and force axis.
    t0=5000
    nplot=2500
    curves=np.zeros((nplot+1,2))
    crop=a['contacts2'][t0:t0+nplot+1,1]
    curves[:len(crop),0]=crop
    curves[:len(crop),1]=np.maximum(a['device2'][t0:t0+nplot+1,1],0)*scale/.60
    if j>=t0:
        graph(d,x,top+45,w-1,90,curves.T,scale,[AMBER,BLUE],min(j-t0,nplot))
    else:
        for y in [0,45,90]:d.line((x,top+45+y,x+w-1,top+45+y),fill=LINE)
    for i in range(6):
        text(d,x+8+i*(w-16)//5,top+162,str(i+10),20,SUB,num=True,anc='mm')
    text(d,x,top+209,'冲量   %.3f N·s'%a['impulse'][j],23,FG)
    if a['dt'] is not None and j*.002>=a['dt']-1.e-7:
        text(d,x+w,top+209,'决策   %.2f s'%a['dt'],23,SUB,anc='rm')
    elif a['hit'] is not None and j*.002>=a['hit']:
        text(d,x+w,top+209,'首次触杆   %.2f s'%a['hit'],23,SUB,anc='rm')

def scene(A,rooms,tick,both,scale,failed=False):
    title='机械锁死 · 接触峰值上限 20 N' if failed else ('接触对照' if both else '未知阻力 · 主动试探')
    im,d=canvas(title,'MuJoCo    /    1.0×     ·     %05.2f s'%(tick*.02),'FIRST LIGHT    /    LOAD')
    size=(600,340) if both else ((910,570) if failed else (600,570))
    w,h=size
    for i,a in enumerate(A):
        row,col=divmod(i,3)
        x=[36,974][i] if failed else XS[col]
        y=159+row*452
        n=len(a['time'])-1
        k=min(n,tick)
        status,color=event(a,k,tick>=n)
        role=CAPTIONS[METHODS.index(a['method'])] if a['method'] in METHODS else ('冻结 P2.0.3' if a['method']=='P203' else a['method'])
        label=role if failed else (LABELS[col]+'   /   '+role if both else LABELS[col])
        text(d,x,y-33,label,24 if both else 27,FG,True)
        text(d,x+w,y-33,status,23,color,True,anc='rm')
        im.paste(panel(a,rooms[i],tick,w,h,both),(x,y))
        if both:
            text(d,x,y+h+29,'杆角   %.3f rad'%max(0.,a['device2'][k*10,1]),22,BLUE)
            text(d,x+w,y+h+29,'峰值   %.2f N'%a['peak'][k*10],22,AMBER,True,anc='rm')
        else:detail(a,tick,im,d,x,y+h+31,w,scale)
    if both:
        bottom(d,'各列由同一初态起步。峰值为掌缘与拨板接触力。加深量为控制目标增量。','原速重看    /    2 ms 物理步')
    elif failed:
        bottom(d,f'10–15 s    /    橙线为接触力 0–{scale} N，蓝线为杆角 0–0.60 rad。两侧都未通电。','相同初态    /    种子 2510300')
    else:
        bottom(d,f'10–15 s 局部曲线    /    橙线为掌缘与拨板接触力 0–{scale} N，蓝线为杆角 0–0.60 rad。','仿真测量仅作回放标注')
    return im

def encode(failed=False,preview=False):
    A=[load(tag,method,preview) for method in METHODS for tag in (['failed'] if failed else TAGS)]
    if failed:
        assert all(a['case']['locked'] and a['case']['seed']==2510300 and not a['r']['power'] for a in A)
        assert A[0]['r']['safe'] and A[1]['method']=='P203' and A[1]['peak'][-1]>20
    for a in A[1:]:
        for key in ['qpos','qvel']:np.testing.assert_array_equal(a[key][0],A[0][key][0])
    scale=max(2,int(np.ceil(max(a['peak'][-1] for a in A))))
    shots=[]
    def shot(cols,start):
        stop=max(len(A[i]['time']) for i in cols)-1
        shots.append(dict(columns=list(cols),start_tick=start,frames=(stop-start+1)//2+22,end_cards=True))
    if failed:shot(range(2),482)
    else:
        shot(range(3),0)
        shot(range(6),514)
    if not preview:
        movie=Film(FAIL if failed else MOVIE,dict(inputs=[a['src'] for a in A],shots=shots,
            note='Each shot displays 50 Hz tick start_tick + frame_in_shot*2 until its own end, then an explicit status card. All numbers use only measurements as of this tick. The 500 Hz monitor drives the indicator lamps.',
            scale_N=scale,scale_rad=.60),BOOK)
    for idx,shot in enumerate(shots):
        both=idx==1
        group=[A[i] for i in shot['columns']]
        size=(600,340) if both else ((910,570) if failed else (600,570))
        rooms=[]
        try:
            for a in group:rooms.append(Room(a,*size))
            picks=[k for k in [0,206,294,310,385,413] if shot['start_tick']<=2*k<shot['start_tick']+2*shot['frames']]
            indices=[k-shot['start_tick']//2 for k in picks] if preview else range(shot['frames'])
            for f in indices:
                tick=shot['start_tick']+2*f
                im=scene(group,rooms,tick,both,scale,failed)
                if preview:
                    text(ImageDraw.Draw(im),960,90,'LAYOUT ONLY  /  P203',20,PINK,True,anc='mm')
                    im.resize((1152,648),Image.Resampling.LANCZOS).save(O/f'test_{idx}_{tick}.jpg',quality=94)
                else:
                    if tick in [588,620,770]:im.save(O/f'{movie.path.stem}_{idx}_{tick}.jpg',quality=96,subsampling=0)
                    movie.append(im)
        finally:
            for room in rooms:room.close()
    if not preview:movie.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample',action='store_true')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--failed-only',action='store_true')
    parser.add_argument('--main-only',action='store_true')
    args=parser.parse_args()
    if args.sample:encode(preview=True)
    elif args.check:
        for p in (MOVIE,FAIL):
            if p==FAIL and not (R/'failed_active.npz').exists():continue
            stem=BOOK/p.stem
            assert verify(p,stem)==read(stem.with_suffix('.qc.json'))
            print(p.name,'verified')
    else:
        if not args.failed_only:encode()
        if not args.main_only and (R/'failed_active.npz').exists():encode(failed=True)
