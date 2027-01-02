"""Real-time P205 support and P206 paired motion review, full-rate CMU timing and anonymous ratings."""
from pathlib import Path
import sys,random,csv
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path[:0]=[str(T/'p204/film'),str(T)]
from studio import *
from p203.film.make import human
from p202.lab.force import replay
from p201.measures201 import metrics
BOOK=O/'audit'
R=O.parent/'run'
BLIND=O/'blind'
MAIN=O/'Stride.mp4'
LABEL=['P2.0.5','P2.0.6','真人动捕']
COLOR=[BLUE,GREEN,AMBER]
CLIPS=['08_04','16_33','18_02']
TITLES=['巡航 · 步幅与摆臂','减速 · 连续落脚','停靠 · 抬腕与前倾','承重 · 双足与重心','靠近设备 · 连续作业']
IDS=range(2166100,2166116)
def source(seed,v):
    return R/'traces'/f'{seed}_{["P205","P206"][v]}.npz'
def pair(seed,sample=False):
    A=[trace(source(seed,0 if sample else v)) for v in range(2)]
    for name in ['seed','dist','side','g','mu','resistance','locked']:assert A[0]['case'][name]==A[1]['case'][name]
    for key in ('qpos','qvel'):np.testing.assert_array_equal(A[0][key][0],A[1][key][0])
    if not sample:assert A[0]['src']['state']!=A[1]['src']['state']
    return A
def select():
    for sd in IDS:
        with np.load(source(sd,0)) as old,np.load(source(sd,1)) as new:
            if all(json.loads(str(z['result']))['success'] for z in (old,new)):return sd
    raise RuntimeError('No complete pair')
def measure(a):
    r=a['r']
    d=replay(a)
    g=d['ground'][1:,:,:,2].reshape(-1,10,2,4).mean(1).sum(2)
    a['grf']=np.vstack(([0.,0.],g))
    s=metrics(a,r)
    a['stop']=s['rest']
    a['steps']=s['steps_log']
    f=a['feet'].mean(2)
    a['lateral']=100*(a['com'][:,1]-f[:,:,1].mean(1))
    a['gap']=100*(f[:,0,0]-f[:,1,0])
    a['peak']=np.maximum.accumulate(a['contacts2'][:,1])
    a['imp']=np.cumsum(a['contacts2'][:,1])*.002
    a['pwr']=float(np.flatnonzero(a['power2'][:,1])[0]*.002)
    a['onset']=float(s['onset'])
    w=(a['time']>1.)&(a['time']<r['approach_done']-.75)
    x=a['qpos'][w,0]
    a['v']=float((x[-1]-x[0])/np.ptp(a['time'][w]))
    a['src'].update(v=a['v'],cadence=float(s['cadence']),step_cm=float(s['step_cm']),stop=float(s['rest']),
        steps=s['steps_log'],onset=a['onset'],power=a['pwr'],success=r['success'],peak_N=float(a['peak'][-1]),impulse_Ns=float(a['imp'][-1]),
        dynamics_exact=True,grf_sha=hashlib.sha256(g.tobytes()).hexdigest())
def capture():
    Hs=[]
    for name in CLIPS:
        h=human(name)
        assert float(npz(T/h['path'])['fps'])==120.
        h['src']=dict(path=h['path'],sha256=h['sha'],ticks=len(h['pts']),pitch=float(h['pitch_deg']),fps=120,
            speed=float((h['pts'][-1,0,0]-h['pts'][0,0,0])*120/(len(h['pts'])-1)))
        Hs.append(h)
    return Hs
def shots(A,Hs):
    rest=[round(a['stop']*50) for a in A]
    start=[[54,54],[k-91 for k in rest],[k-36 for k in rest],[k-135 for k in rest],[185,185]]
    lengths=[round(len(h['pts'])*25/120) for h in Hs]+[104,(max(len(a['time']) for a in A)-185)//2+24]
    out=[]
    for i,(x,n) in enumerate(zip(start,lengths)):
        row=dict(title=TITLES[i],start_tick=min(x),start_ticks=x,frames=n,columns=[0,1],end_cards=i==4)
        if i<3:row.update(human=2+i,samples=[round(j*120/25) for j in range(n)])
        out.append(row)
    return out
def validate(plan,inputs):
    for i,row in enumerate(plan):
        for col,k in enumerate(row['start_ticks']):
            assert k>=0
            if not row['end_cards']:assert k+2*(row['frames']-1)<inputs[col]['ticks']
        if i<3:
            assert row['samples'][-1]<inputs[row['human']]['ticks']
            assert all(abs(v/120-j/25)<=1/240+1e-8 for j,v in enumerate(row['samples']))
def tri(room,A,h,i,s,f):
    im,d=canvas(TITLES[i],'原速   1.0×     /     25 fps','FIRST LIGHT    /    STRIDE')
    for j,a in enumerate(A+[h]):
        person=j==2
        k=s['samples'][f] if person else s['start_ticks'][j]+2*f
        t=k/(120 if person else 50)
        x=36+j*624
        text(d,x,129,LABEL[j],28,COLOR[j],True)
        if person:text(d,x+142,129,'CMU  '+CLIPS[i],23,FG)
        text(d,x+600,129,f'{t:05.2f} s',23,SUB,num=True,anc='rm')
        for row in range(2):
            front=row==0
            y=163+row*370
            z=.905 if person else .68
            goal=np.array([(h['track'] if person else a['cx'])[k]+(.0 if front else .07),h['cy'] if person else 0.,z])
            cam=angle(goal,0. if front else (-96. if i!=2 else -109.),4.02 if person else 3.12,6.,30.)
            im.paste(room.get(a,k,cam,person,cabinet=i>0 and not front,marker=front),(x,y))
            if not j:text(d,x+14,y+27,['正面','侧面'][row],19,FG,True)
        if person:
            line=['步行    /    骨盆前进 %.2f m/s'%h['src']['speed'],'自然减速停下    /    120 Hz','走近握手    /    120 Hz'][i]
        else:
            m=a['src']
            line=[f"{a['v']:.3f} m/s     ·     {m['step_cm']:.1f} cm     ·     {m['cadence']:.0f} 步/分",
                  f"停稳   {a['stop']:.2f} s     ·     质心横移   {a['lateral'][k]:+.1f} cm",
                  f"抬腕比停稳{'早' if a['onset']<=a['stop'] else '晚'}   {abs(a['stop']-a['onset']):.2f} s"][i]
        text(d,x+300,945,line,24,COLOR[j],True,anc='mm')
    bottom(d,['机器人行走指标依次为实测速度、触地前后脚距中位数和步频。人体与机器人速度不同。',
           '机器人按停稳时刻对齐。质心横移相对双脚中点，向左为正。正面隐藏机柜。',
           '真人握手仅供抬臂时序参考。两条机器人轨迹按停稳时刻对齐。'][i],'绿点为机器人质心或真人骨盆')
    return im

def footmap(d,x,a,k):
    # Place contact tracks in true metric world coordinates, never in camera pixel space.
    mid=a['cx'][k]
    def pixel(p):return (x+456+round(850*(p[0]-mid)),855-round(470*p[1]))
    d.rectangle((x,736,x+911,974),fill='#102232')
    for n in range(int(mid*10)-7,int(mid*10)+8):
        px=x+456+round(850*(n*.1-mid))
        if x+8<px<x+903:d.line((px,746,px,963),fill=LINE,width=1)
    d.line((x+6,855,x+905,855),fill=LINE)
    for j,c in enumerate((BLUE,AMBER)):
        foot=a['feet'][:,j].mean(1)
        track=[pixel(p) for p in foot[max(0,k-62):k+1] if abs(p[0]-mid)<.5 and abs(p[1])<.215]
        if len(track)>1:d.line(track,fill=c,width=3,joint='curve')
        y0=foot[k]
        if abs(y0[1])<.215:
            heel=pixel(a['feet'][k,j,:2].mean(0));toe=pixel(a['feet'][k,j,2:].mean(0))
            d.line((heel,toe),fill=c,width=14 if a['grf'][k,j]>20. else 4)
            for p in [heel,toe]:d.ellipse((p[0]-5,p[1]-5,p[0]+5,p[1]+5),fill=FG)
    pts=[pixel(p) for p in a['com'][max(0,k-62):k+1] if abs(p[0]-mid)<.50 and abs(p[1])<.215]
    if len(pts)>1:d.line(pts,fill=GREEN,width=3)
    px,py=pixel(a['com'][k])
    d.ellipse((px-8,py-8,px+8,py+8),fill=GREEN,outline=BG,width=2)
    text(d,x+15,759,'左脚   %.0f N'%a['grf'][k,0],20,BLUE,True)
    text(d,x+15,949,'右脚   %.0f N'%a['grf'][k,1],20,AMBER,True)
    text(d,x+894,759,'质心横移   %+.1f cm'%a['lateral'][k],20,GREEN,True,anc='rm')
    text(d,x+894,949,'前后脚距   %.1f cm'%abs(a['gap'][k]),20,FG,anc='rm')

def pair_frame(room,A,i,s,f):
    close=i==3
    im,d=canvas(TITLES[i],'停稳对齐   /   1.0×' if close else '同步原速   /   %.2f s'%((s['start_tick']+f*2)*.02),'FIRST LIGHT    /    '+('FOOTWORK' if close else 'TASK'))
    for j,a in enumerate(A):
        x=36+j*936
        k=s['start_ticks'][j]+2*f
        n=len(a['time'])-1
        q=min(k,n);t=q*.02
        text(d,x,129,LABEL[j],29,COLOR[j],True)
        if close:
            text(d,x+912,129,f"相对停稳   {t-a['stop']:+.2f} s",23,SUB,anc='rm')
            cam=angle(np.array([a['cx'][k]+.06,0,.211]),-111,1.135,10.,30.)
            im.paste(room.get(a,k,cam,cabinet=False),(x,163))
            footmap(d,x,a,k)
            hits=[e for e in a['steps'] if e[0]<=t+1e-7]
            if hits:
                when,dx,side=hits[-1]
                text(d,x+18,199,f"最近触地    {['左','右'][side]}脚   {when:.2f} s     /     {100*dx:+.1f} cm",22,FG,True)
            continue
        on=a['power2'][q*10,1]
        word='已复电' if on else '已开门' if a['power2'][q*10,0] else '未通电'
        text(d,x+912,129,word,23,GREEN if on else SUB,True,anc='rm')
        if k<=n:
            c=a['case']
            u=ease((t-6.66)/1.65)*(1-ease((t-12.88)/1.7))
            aim=(1-u)*np.array([a['cx'][k]+.13,.0,.69])+u*np.array([c['dist']+.20,c['side']-.13,.983])
            cam=angle(aim,-109-21*u,3.13-1.72*u,7.,31.-4*u)
            im.paste(room.get(a,k,cam),(x,163))
        else:
            d.rectangle((x,163,x+911,709),fill='#112534')
            text(d,x+456,394,'复电 · 撤手站稳',37,GREEN,True,anc='mm')
            text(d,x+456,465,'回合结束   %.2f s'%t,24,SUB,anc='mm')
        for col,(event,label) in enumerate([(a['stop'],'停稳'),(a['r']['door_contact'],'触门'),(a['r']['lever_contact'],'触杆'),(a['pwr'],'复电')]):
            xx=x+114+228*col
            color=(AMBER if col==3 else COLOR[j]) if t>=event else DIM
            text(d,xx,773,label,24,color,True,anc='mm')
            text(d,xx,820,f'{event:.2f} s',23,color,num=True,anc='mm')
        d.line((x,866,x+912,866),fill=LINE,width=2)
        text(d,x,930,'峰值   %.2f N'%a['peak'][q*10],25,AMBER,True)
        text(d,x+455,930,'冲量   %.3f N·s'%a['imp'][q*10],24,FG,anc='mm')
        text(d,x+912,930,'杆角   %.3f rad'%max(0.,a['device2'][q*10,1]),23,FG,anc='rm')
    if close:bottom(d,'下方为足迹俯视图。竖线间距 10 cm，横向位移按比例压缩。粗线表示承重超过 20 N。','绿线为质心轨迹    /    2 ms 重放')
    else:bottom(d,'重新播放第 3.70 秒起的同一回合。峰值和冲量为掌缘对拨板的法向接触。',f"同一初态   /   种子 {A[0]['case']['seed']}")
    return im

def render(sample):
    seed=2166101 if sample else select()
    A=pair(seed,sample)
    room=Room(A[0],600,360)
    try:
        for a in A:measure(a)
        Hs=capture()
        plan=shots(A,Hs)
        inputs=[a['src'] for a in A+Hs]
        validate(plan,inputs)
        if not sample:
            movie=Film(MAIN,dict(inputs=inputs,shots=plan,seed=seed,force_script=sha(T/'p202/lab/force.py'),
                selection='First paired seed completed by both policies. No ranking by improvement.',
                credit='Carnegie Mellon University Graphics Lab Motion Capture Database, NSF EIA-0196217. BVH conversion by Bruce Hahne (cgspeed, 2010).',
                note='Per-column tick = start_ticks[column] + 2*f. CMU indices are given by samples. Shot 4 uses a horizontal world plot with 850 pixels/m along x, 470 pixels/m along y.'),BOOK)
        for i,s in enumerate(plan):
            if i==3:
                room.close()
                room=Room(A[0],912,546)
            picks=[s['frames']//2] if i<3 else [19,57,80] if i==3 else [72,119,206,255]
            for f in (picks if sample else range(s['frames'])):
                im=tri(room,A,Hs[i],i,s,f) if i<3 else pair_frame(room,A,i,s,f)
                if sample:
                    text(ImageDraw.Draw(im),960,91,'P205 ONLY / LAYOUT',20,PINK,True,anc='mm')
                    im.resize((1152,648),Image.Resampling.LANCZOS).save(O/f'test_{i}_{f}.jpg',quality=93)
                else:
                    if f in picks:im.save(O/f'Stride_{i}_{f}.jpg',quality=96,subsampling=0)
                    movie.append(im)
        if not sample:movie.close()
    finally:room.close()

if __name__=='__main__':
    if '--check' in sys.argv:
        meta=read(BOOK/'Stride.json')
        validate(meta['shots'],meta['inputs'])
        assert meta['force_script']==sha(T/'p202/lab/force.py')
        assert verify(MAIN,BOOK/'Stride')==read(BOOK/'Stride.qc.json')
        print('Stride.mp4 verified')
    else:render('--sample' in sys.argv)
