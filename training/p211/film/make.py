"""Real-time paired comparison of the active P210 baseline and P211 cabinet controller."""
from pathlib import Path
import sys, argparse
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path[:0]=[str(T/'p204/film'),str(T)]
from studio import *
from p20.arm.audit import origin
from p116.cabinet import Monitor
R=O.parent/'run/film'
BOOK=O/'audit'
VERSIONS=['P210','P211']
NAMES=['P2.1.0','P2.1.1']
MAIN=O/'Compliance.mp4'
LIMITS=O/'EdgeCases.mp4'
NORMAL=['normal','tight','locked']
WORDS=dict(normal='常规',tight='偏紧',locked='机械锁死',friction='高静摩擦',damping='强阻尼',overload='过载',ood='未见组合')
ACTION=dict(press='常规按压',medium='中等加压',deep='深按',slow='高阻按压',reject='撤手')
SIZE=(910,526)

def audit(a):
    c=a['case']
    m,d,_,_=origin(c)
    if not c['locked']:
        m.dof_damping[-1]=c['damping']*.020
        m.dof_frictionloss[-1]=c['friction']*.006
        mj.mj_forward(m,d)
    mon=Monitor(m)
    n=len(a['time2'])
    subs=np.zeros((n,6))
    q=np.empty_like(a['qpos'])
    v=np.empty_like(a['qvel'])
    u=a.get('ctrl2')
    if u is None:u=np.vstack([a['ctrl'][0],np.repeat(a['ctrl'][1:],10,axis=0)])
    assert u.shape==(n,29) and np.isfinite(u).all()
    np.testing.assert_array_equal(u[0],d.ctrl)
    assert (u>=m.actuator_ctrlrange[:,0]-1.e-10).all() and (u<=m.actuator_ctrlrange[:,1]+1.e-10).all()
    for i in range(len(q)):
        if i:
            for j in range(i*10-9,i*10+1):
                d.ctrl[:]=u[j]
                mj.mj_step(m,d)
                mon.step(d)
                subs[j]=[mon.fd,mon.fl,mon.door,mon.lever,mon.opened,mon.power]
            mj.mj_fwdPosition(m,d)
        q[i]=d.qpos
        v[i]=d.qvel
    assert not d.warning.number.any() and not d.xfrc_applied.any() and not d.qfrc_applied.any()
    for key,x in [('qpos',q),('qvel',v),('contacts2',subs[:,:2]),('device2',subs[:,2:4]),('power2',subs[:,4:])]:
        np.testing.assert_array_equal(a[key],x,err_msg=key)
    a['src'].update(exact_replay=True,ctrl2_sha256=hashlib.sha256(u.tobytes()).hexdigest(),recorded_ctrl2='ctrl2' in a)

def load_pair(label,sample=False):
    A=[]
    for j,tag in enumerate(VERSIONS):
        p=(T/'p210/run/film'/f'{label}_active.npz') if sample else R/f'{label}_{tag}.npz'
        a=trace(p)
        c=a['case']; r=a['r']
        if not sample and j:assert 'ctrl2' in a,p
        audit(a)
        f=a['contacts2'][:,1]
        touch=np.flatnonzero(f>=.065)
        on=np.flatnonzero(a['power2'][:,1])
        dt=float(r.get('decision_t',a.get('decision_t',np.nan)))
        a.update(impulse=.002*np.cumsum(f),peak=np.maximum.accumulate(f),version=j,
            hit=float(.002*touch[0]) if touch.size else None,power_t=float(.002*on[0]) if on.size else None,
            action=str(r.get('action',a.get('action',''))),decision=dt if np.isfinite(dt) and dt>0 else None)
        a['trip']=r['protect'][0][0] if r.get('protect') else None
        a['yield_mm']=np.zeros(len(f))
        if 'compliance' in a:
            data=a['compliance']
            ids=np.rint(500*data[:,0]).astype(int)
            assert np.all(np.diff(ids)==1)
            a['yield_mm'][ids]=data[:,1]*1000.
        a['yield_max']=np.maximum.accumulate(a['yield_mm'])
        a['src'].update(policy=str(a.get('policy',r.get('method',tag))),label=label,version=tag,
            power_time=a['power_t'],first_force=a['hit'],action=a['action'],decision=a['decision'],
            peak=float(a['peak'][-1]),impulse=float(a['impulse'][-1]),stable=r['stable'],clear=r.get('clear',r.get('cleared')),
            protect_time=a['trip'],reflex=bool(r.get('reflex',False)),yield_max_mm=float(a['yield_max'][-1]),
            fall=r['fall'],power=r['power'],success=r['success'],duration=float(a['time'][-1]))
        assert np.isclose(a['peak'][-1],r.get('peak',a['peak'][-1]))
        if A:
            assert A[0]['case']==a['case']
            for key in ['qpos','qvel']:np.testing.assert_array_equal(A[0][key][0],a[key][0])
            if not sample:assert A[0]['src']['state']!=a['src']['state']
        A.append(a)
        print(label,tag,'exact replay',c['seed'],a['action'],round(a['src']['peak'],2),round(a['src']['impulse'],3),flush=True)
    return A

def outcome(a):
    s=a['src']
    if s['fall']:return '跌倒',PINK
    if not s['stable'] or not s['clear']:return '撤手或站稳未通过',PINK
    if s['power']:return '复电 · 撤手站稳',GREEN
    if a['trip'] is not None:return ('保护卸力 · 未复电',AMBER)
    if a['action']=='reject':
        return ('保护撤手 · 未通电',AMBER) if a['case']['condition'] in ('locked','overload') else ('误拒 · 未复电',PINK)
    return '未复电 · 已撤手',PINK

def status(a,k):
    t=k*.02
    if k>=len(a['time'])-1:return outcome(a)
    if a['trip'] is not None and t>=a['trip']-1.e-7:
        return ('保护卸力 · '+('已复电' if a['power2'][10*k,1] else '未复电'),AMBER)
    if a['power2'][10*k,1]:return '已复电',GREEN
    if a['decision'] is not None and t>=a['decision']-1.e-7:
        return '已决策 · '+ACTION.get(a['action'],a['action']),AMBER
    if a['r'].get('probe_start',np.inf)<=t:return '采集试探响应',BLUE
    if a['hit'] is not None and t>=a['hit']:return '已触杆',BLUE
    if a['power2'][10*k,0]:return '已开门',FG
    if a['contacts2'][:10*k+1,0].max()>.065:return '推门',FG
    return '走近与对位',SUB

def image_at(room,a,tick):
    if tick>len(a['time'])-1:
        card=Image.new('RGB',SIZE,'#142738')
        d=ImageDraw.Draw(card)
        msg,col=outcome(a)
        text(d,455,214,msg,37,col,True,anc='mm')
        text(d,455,289,'回合结束   %.2f s'%a['time'][-1],25,FG,anc='mm')
        return card
    t=tick*.02
    c=a['case']
    far=np.array([a['cx'][tick]+.135,.0,.69])
    close=np.array([c['dist']+.236,c['side']-.14,.982])
    blend=ease((t-6.44)/1.76)*(1-ease((t-13.53)/1.26))
    aim=far+(close-far)*blend
    return room.get(a,tick,angle(aim,-108-23*blend,3.12-1.78*blend,7.,31.-6.5*blend))

def plot(a,k,d,x,limit):
    j=k*10
    w=910
    f=a['contacts2'][:,1]
    t0=5500;span=1750
    y=815;ht=96
    for tick in range(8):
        xx=x+round(w*tick/7)
        d.line((xx,y-5,xx,y+ht),fill=LINE)
        text(d,xx,y+ht+24,f'{11+tick*.5:.1f}',18,SUB,num=True,anc='lm' if tick==0 else 'rm' if tick==7 else 'mm')
    for v in [0,limit*.5,limit]:
        y0=y+round(ht*(1-v/limit))
        d.line((x,y0,x+w,y0),fill=LINE)
    if limit>=20:
        yt=y+round(ht*(1-20/limit))
        for dx in range(0,w,20):d.line((x+dx,yt,x+dx+10,yt),fill=PINK,width=2)
    if j>=t0:
        idx=np.arange(t0,min(j,t0+span)+1)
        xx=x+np.rint(w*(idx-t0)/span)
        yy=y+ht-np.rint(ht*f[idx]/limit)
        if len(idx)>1:d.line(list(zip(xx.tolist(),yy.tolist())),fill=AMBER,width=3,joint='curve')
        if j<=t0+span:d.line((xx[-1],y,xx[-1],y+ht),fill=SUB,width=1)
    if a['decision'] is not None and j*.002>=a['decision']-1.e-7 and 11.<=a['decision']<=14.5:
        xx=x+round((a['decision']-11.)*w/3.5)
        d.line((xx,y-3,xx,y+ht+2),fill=BLUE,width=2)
        d.polygon([(xx-5,y-6),(xx+5,y-6),(xx,y+2)],fill=BLUE)
    text(d,x,721,'加载峰值',21,SUB)
    text(d,x+123,721,'%.2f N'%a['peak'][j],28,PINK if a['peak'][j]>20 else AMBER,True)
    text(d,x+366,721,'冲量',21,SUB)
    text(d,x+435,721,'%.3f N·s'%a['impulse'][j],25,PINK if a['impulse'][j]>2.5 else FG,True)
    text(d,x+w,721,'杆角    %.3f rad'%max(0,a['device2'][j,1]),23,FG,anc='rm')
    if a['hit'] is not None and j*.002>=a['hit']:text(d,x,772,'触杆    %.3f s'%a['hit'],21,SUB)
    if a['decision'] is not None and j*.002>=a['decision']-1.e-7:
        text(d,x+365,772,'决策    %.3f s'%a['decision'],21,BLUE)
    if a['power_t'] is not None and j*.002>=a['power_t']:text(d,x+w,772,'复电    %.3f s'%a['power_t'],21,GREEN,anc='rm')

def scene(A,rooms,shot,f):
    tick=shot['start_tick']+2*f
    t=tick*.02
    im,d=canvas(shot['title'],'原速   1.0×    /    %.2f s'%t,'FIRST LIGHT    /    CONTACT')
    for col,(a,room,x) in enumerate(zip(A,rooms,[36,974])):
        k=min(len(a['time'])-1,tick)
        msg,c=status(a,k)
        text(d,x,128,NAMES[col],28,[BLUE,GREEN][col],True)
        aux='模拟力反馈' if a['src']['reflex'] else ('本体辨识' if col else '主动试探')
        text(d,x+145,128,aux,22,SUB)
        if a['peak'][k*10]>20 or a['impulse'][k*10]>2.5:msg+='   /   超限';c=PINK
        text(d,x+910,128,msg,23,c,True,anc='rm')
        im.paste(image_at(room,a,tick),(x,161))
        if a['src']['reflex'] and a['decision'] is not None and k*.02>=a['decision']:
            d.rounded_rectangle((x+15,627,x+336,673),radius=6,fill=BG)
            text(d,x+31,650,'卸力指令峰值   %.2f mm'%a['yield_max'][k*10],21,GREEN,True)
        plot(a,k,d,x,shot['scale_N'])
        d.line((x,976,x+910,976),fill=LINE,width=2)
        d.line((x,976,x+round(910*k/(len(a['time'])-1)),976),fill=[BLUE,GREEN][col],width=3)
    cap='11–14.5 s    /    橙线为掌缘与拨板的法向力，纵轴 0–%d N。蓝线标出决策时刻。'%shot['scale_N']
    if shot['scale_N']>=20:cap+='红色虚线为 20 N。'
    bottom(d,cap,f"种子 {A[0]['case']['seed']}    /    2 ms 采样")
    return im

def render(labels,path,sample=False):
    # All cabinet models have identical mesh geometry. Open one renderer early,
    # before starting ffmpeg. Dynamic replay still uses each case's physics.
    ref=trace(T/'p210/run/film/normal_active.npz' if sample else R/f'{labels[0]}_P210.npz')
    room=Room(ref,*SIZE)
    groups=[load_pair(label,sample) for label in labels]
    assert all(a['case'][key]==ref['case'][key] for A in groups for a in A for key in ('dist','side'))
    shots=[]
    for i,A in enumerate(groups):
        k0=220 if i==0 and path==MAIN else 514
        n=max(len(a['time']) for a in A)
        scale=max(5,5*int(np.ceil(max(a['peak'][-1] for a in A)/5)))
        title=WORDS[A[0]['case']['condition']]+'  ·  '+('阻力与退出' if A[0]['case']['locked'] else '接触与复电')
        shots.append(dict(title=title,columns=[i*2,i*2+1],start_tick=k0,frames=(n-k0)//2+24,
                          end_cards=True,scale_N=scale))
    if not sample:
        movie=Film(path,dict(inputs=[a['src'] for A in groups for a in A],shots=shots,
            note='Both controllers share the original simulation clock. Tick = start_tick + 2*f until end, then status card. Timeline uses only up-to-tick samples at 500 Hz. All impulses integrate every recorded contact force, including small forces.',
            force_interval_s=[11.,14.5],max_N=20.,max_Ns=2.5),BOOK)
    for idx,(A,s) in enumerate(zip(groups,shots)):
        rooms=[room,room]
        try:
            picks=[(k-s['start_tick'])//2 for k in (358,461,584,624,665,776) if k>s['start_tick']]
            for f in (picks if sample else range(s['frames'])):
                im=scene(A,rooms,s,f)
                if sample:
                    text(ImageDraw.Draw(im),960,90,'LAYOUT ONLY / P210',20,PINK,True,anc='mm')
                    im.resize((1152,648),Image.Resampling.LANCZOS).save(O/f'test_{idx}_{f}.jpg',quality=93)
                else:
                    if f in picks[-3:]:im.save(O/f'{path.stem}_{idx}_{f}.jpg',quality=96,subsampling=0)
                    movie.append(im)
        finally:
            if idx==len(groups)-1:room.close()
    if not sample:movie.close()
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--sample',action='store_true')
    arg.add_argument('--check',action='store_true')
    arg.add_argument('--edge',nargs='+')
    opts=arg.parse_args()
    if opts.sample:render(['normal'],MAIN,True)
    elif opts.check:
        for movie in [MAIN,LIMITS]:
            if movie==LIMITS and not movie.exists():continue
            assert verify(movie,BOOK/movie.stem)==read(BOOK/f'{movie.stem}.qc.json')
            print(movie.name,'verified')
    elif opts.edge:render(opts.edge,LIMITS)
    else:render(NORMAL,MAIN)
