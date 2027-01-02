"""Actual trial data only. 50 to 25 fps by taking alternate ticks. Native CMU at 120 Hz."""
from pathlib import Path
import sys,os,argparse
O=Path(__file__).resolve().parent; T=O.parents[1]
sys.path[:0]=[str(T/'p204/film'),str(T)]
from studio import *
from p203.film.make import human,BOX
from physics import STATS,src,SOURCE
BOOK=O/'manifest'
TAGS=['P206','P207','Mild','New']
NAMES=dict(P206='P2.0.6',P207='P2.0.7',Mild='P2.0.7',New='P2.0.8',CMU='CMU 08_04')
MODE=dict(P206='旧版控制',P207='冻结版',Mild='节奏调整',New='动捕风格',CMU='真人动捕')
COL=dict(P206='#B9C7D8',P207='#91C7FF',Mild='#BDA5FF',New='#65F0C4',CMU='#FFC980')
BG='#0B1018'; TEXT='#EFF3F9'; MUTED='#A8B5C7'; GRID='#2A3C4C'; L='#67C1FF'; R='#FFB465'; M='#63FFCE'
WIDTH=450;HEIGHT=640
def dataset(seed,tag):
    p=src(seed,tag)
    info=read(STATS/p.with_suffix('.json').name)
    r=info['row']
    assert info['software']==SOURCE and sha(p)==r['sha256'] and r['tag']==tag and r['seed']==seed
    ap=STATS/p.name
    assert sha(ap)==r['aux_sha']
    a=npz(p)
    if tag=='New':
        assert (a['source']=='style208').all() and not a['assist'].any()
    n=len(a['time'])
    np.testing.assert_allclose(a['time'],np.arange(n)*.02,atol=1e-8,rtol=0.)
    assert r['exact'] and n==r['ticks']
    a.update(npz(ap))
    a.update(r=r,case=json.loads(str(a['scenario'])),tag=tag,cx=smooth(a['qpos'][:,0],10),cy=smooth(a['qpos'][:,1],10),
         power2=np.zeros((10*n,2),bool),src=dict(tag=tag,ticks=n,path=r['path'],sha256=r['sha256'],metrics=r,
               audit=ap.relative_to(T).as_posix(),policy=str(a['policy']),actor=info['actor']))
    return a
def live_reference():
    h=human('08_04')
    assert float(npz(T/h['path'])['fps'])==120
    speed=120*(h['pts'][-1,0,0]-h['pts'][0,0,0])/(len(h['pts'])-1)
    h.update(tag='CMU',src=dict(tag='CMU',path=h['path'],sha256=h['sha'],ticks=len(h['pts']),fps=120,
       pitch_deg=float(h['pitch_deg']),speed=float(speed)))
    return h
class Gallery(Room):
    def studio(self,anchor):
        super().studio(anchor)
        x,y=anchor[:2]
        # Additional photographic rim, stationary ruler and target: display model only.
        sc=self.scene
        li=sc.lights[sc.nlight];sc.nlight+=1
        li.type=mj.mjtLightType.mjLIGHT_DIRECTIONAL
        li.headlight=li.castshadow=0
        li.pos[:]=[x+1.,y+2.,2.];li.dir[:]=[-.5,-.8,-.33]
        li.attenuation[:]=(1,0,0);li.cutoff=180;li.exponent=0
        li.ambient[:]=0;li.diffuse[:]=(.22,.28,.36);li.specular[:]=(.12,.19,.27)
        for g in range(sc.ngeom):
            obj=sc.geoms[g]
            if obj.type==BOX and obj.objid<0 and obj.size[2]>3.:
                obj.rgba[:]=(.36,.45,.55,1)
        for j in range(-10,11):
            n=int(round(x*10))+j
            self.add(BOX,[.002,.038 if n%5==0 else .015,.0004],[n*.1,-.335,-.0004],(.47,.61,.68,1))
        if self.target is not None and abs(x-self.target)<1.5:
            self.add(BOX,[.005,.5,.0004],[self.target,0.,-.0003],(.32,.85,.69,1))
    def render(self,a,k,view):
        self.target=None
        if a['tag']=='CMU':
            p=np.array([a['track'][k],a['cy'],.765])
            return self.get(a,k,angle(p,0 if view=='front' else -93.,3.5,5.,30.),person=True,cabinet=False,marker=view=='front')
        self.target=a['case']['dist']
        if view=='feet':
            p=np.array([a['cx'][k]+.04,a['cy'][k],.196])
            return self.get(a,k,angle(p,-102.,1.88,8.,30.),cabinet=False).crop((0,151,WIDTH,489))
        p=np.array([a['cx'][k]+(.0 if view=='front' else .035),a['cy'][k],.68])
        return self.get(a,k,angle(p,0 if view=='front' else -93.,3.13,5.,30.),cabinet=False,marker=view=='front')
def title(d,chapter,c,view,clock):
    text(d,36,48,'ASTERIA',32,TEXT,True)
    text(d,208,49,'/    G1     +     P2.0.8',23,MUTED)
    text(d,960,48,chapter,32,TEXT,True,anc='mm')
    text(d,1884,48,'原速   1×     /     '+view,24,TEXT,True,anc='rm')
    d.line((36,91,1884,91),fill=GRID,width=2)
    text(d,1884,1038,f'#{c["seed"]}    /    {clock}',22,MUTED,anc='rm')
def metrics(d,x,a):
    tag=a['tag'];col=COL[tag]
    if tag=='CMU':
        text(d,x+225,854,f"骨盆前进    {a['src']['speed']:.3f} m/s",26,col,True,anc='mm')
        text(d,x+225,915,'120 Hz  原始骨架',24,TEXT,anc='mm')
        text(d,x+225,962,'独立留出片段',22,MUTED,anc='mm')
    else:
        r=a['r']
        def fmt(key,f):return f%r[key] if r[key] is not None else '—'
        val=fmt('cruise_mps','%.3f')
        text(d,x+225,854,f'巡航    {val} m/s',26,col,True,anc='mm')
        text(d,x+225,914,'触地脚距    '+fmt('step_cm','%.1f')+' cm',24,TEXT,anc='mm')
        text(d,x+225,962,fmt('cadence_spm','%.1f')+'  步 / 分',23,MUTED,anc='mm')
def endcard(d,x,a):
    r=a['r']
    if r['fall_any']:word,col='跌倒',PINK
    elif r['goal_at_end_and_stable']:word,col='终帧在位，稳站',GREEN
    elif r['end_1s_stable']:word,col='站稳，终帧未在位',AMBER
    else:word,col='末秒未稳站',AMBER
    d.rectangle((x,160,x+449,799),fill='#111E2A')
    text(d,x+225,374,word,32,col,True,anc='mm')
    for j,z in enumerate(['末帧误差    %.1f cm'%r['final_error_cm'],'末帧偏航    %+.1f°'%r['final_yaw_deg'],'结束    %.2f s'%r['duration']]):
        text(d,x+225,455+j*53,z,23,TEXT if j<2 else MUTED,anc='mm')
def floorplot(d,x,a,k):
    y=653
    ox=a['cx'][k]+.025;oy=a['cy'][k]
    scale=536
    d.rectangle((x,508,x+449,799),fill='#101F2D')
    def xy(v):
        return x+225+round((v[0]-ox)*scale),y-round((v[1]-oy)*scale)
    for j in range(round(ox*10)-5,round(ox*10)+6):
        px=xy((j*.1,0))[0]
        if x<px<x+450:d.line((px,515,px,793),fill=GRID,width=1)
    goal=xy((a['case']['dist'],0))[0]
    if x<goal<x+450:d.line((goal,515,goal,793),fill='#5FA08C',width=2)
    d.line((x+1,y,x+447,y),fill=GRID,width=1)
    for j,col in enumerate([L,R]):
        p=a['feet'][k,j];norm=a['grf'][k,j]
        hist=a['feet'][max(0,k-47):k+1,j].mean(axis=1)
        pts=[xy(z) for z in hist if abs(z[0]-ox)<.412 and abs(z[1]-oy)<.257]
        if len(pts)>1:d.line(pts,fill=col,width=2)
        p1,p2=[xy(z.mean(0)) for z in np.split(p,2)]
        if all(x+8<=xx<=x+441 and 516<=yy<790 for xx,yy in [p1,p2]):
            d.line([p1,p2],fill=col,width=16 if norm>20 else 3)
            for xx,yy in (p1,p2):d.ellipse((xx-4,yy-4,xx+4,yy+4),fill=TEXT)
        text(d,x+14,535 if not j else 772,('左脚' if j==0 else '右脚')+'    %.0f N'%norm,21,col,True)
    points=[xy(z) for z in a['com'][max(0,k-47):k+1] if abs(z[0]-ox)<.411 and abs(z[1]-oy)<.25]
    if len(points)>1:d.line(points,fill=M,width=3)
    if points:
        px,py=points[-1]
        d.ellipse((px-8,py-8,px+8,py+8),fill=M,outline=BG,width=1)
def image(room,A,shot,f):
    im=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(im)
    tick=shot['start_tick']+f*2
    view=shot['view']
    if view=='full':view='front' if 3.8<=tick*.02<7.4 else 'side'
    c=A[0]['case'];ref='human' in shot
    title(d,shot['title'],c,dict(side='侧面',front='正面',feet='足部与俯视')[view],f"{c['dist']:g} m    /    指令 {c['request']:.3f} m/s")
    for i,j in enumerate(shot['columns']):
        a=A[j];tag=a['tag'];x=36+466*i
        k=shot['samples'][f] if tag=='CMU' else tick
        n=a['src']['ticks'];col=COL[tag]
        text(d,x,126,NAMES[tag],26,col,True)
        text(d,x+169 if tag=='CMU' else x+106,127,MODE[tag],22,MUTED)
        if k<n:
            text(d,x+449,128,f'{k/(120 if tag=="CMU" else 50):05.2f} s',23,TEXT,num=True,anc='rm')
            im.paste(room.render(a,k,view),(x,160))
            if view=='feet':floorplot(d,x,a,k)
            elif not ref:
                q=a['qpos'][k]
                d.rectangle((x,803,x+449,807),fill=GRID)
                d.rectangle((x,803,x+round(449*np.clip(q[0]/c['dist'],0,1)),807),fill=col)
                text(d,x+15,192,'%.2f m'%q[0],22,TEXT,num=True)
        else:endcard(d,x,a)
        metrics(d,x,a)
    if ref:word='真人与 G1 身高和速度不同，各自按身高取景。'+('绿点为 G1 质心或人体骨盆。' if view=='front' else '真人 120 Hz，仿真控制 50 Hz。')
    elif view=='feet':word='俯视每格 10 cm。蓝色左脚，橙色右脚。粗线表示承重超过 20 N，绿点为质心。'
    elif view=='front':word='绿点为整机质心与地面投影。底部横条为前向进度。'
    else:word='同一起步状态，全程连续积分。目标线为薄荷绿，回合结束后显示终帧判定。'
    d.line((36,1004,1884,1004),fill=GRID,width=2);text(d,36,1038,word,22,MUTED)
    return im
def group(seed,tags):
    A=[dataset(seed,t) for t in tags]
    for key in ['reset_sha256','condition']:assert len({a['r'][key] for a in A})==1
    return A+[live_reference()]
def shots(A):
    ticks=[a['src']['ticks'] for a in A[:4]]
    n=min(ticks)
    full=dict(title='01     同一起点，走到停稳',start_tick=0,frames=(max(ticks)+1)//2+24,
              view='full',columns=[0,1,2,3],valid_frames=[(v+1)//2 for v in ticks],end_cards=True)
    out=[full]
    if n>220:
        count=min(160,(n-50)//2)
        end=min(n-1,min(round(50*(a['r']['stop_s'] or a['r']['duration'])) for a in A[:4])+52)
        out.append(dict(title='02     换重与最后三步',start_tick=max(0,end-2*(count-1)),frames=count,
                 view='feet',columns=[0,1,2,3]))
    h=A[-1];nt=round(h['src']['ticks']*25/120)
    if n>64+2*nt:
        for v in ['side','front']:
            out.append(dict(title='03     真人动捕对照',start_tick=64,frames=nt,view=v,columns=[0,1,3,4],
                            human=4,samples=[round(f*120/25) for f in range(nt)]))
    return out
def make(seed,title,brief=False,layout=False):
    A=group(seed,TAGS if not layout else TAGS[:-1]); S=[] if layout else shots(A)
    if brief:S=S[:1]
    room=Gallery(A[0],WIDTH,HEIGHT)
    try:
        if layout:
            s=dict(title='构图测试',start_tick=64,frames=101,view='front',columns=[0,1,2,3],human=3,samples=[round(f*120/25) for f in range(101)])
            for v in ['side','front']:
                image(room,A,dict(s,view=v),50).save(O/f'layout_{v}.jpg',quality=94)
            return
        movie=Film(O/(title+'.mp4'),dict(inputs=[a['src'] for a in A],shots=S,
             credit='Carnegie Mellon University Graphics Lab Motion Capture Database, NSF EIA-0196217, cgspeed BVH by Bruce Hahne. 08_04, native 120 Hz, constant pitch leveling.',
             note='No playback speed changes. Human sampled at nearest native time, other panels at start_tick+2*f. Identical initial state and command. Camera follows low-pass XY only. Foot loads averaged over last 20 ms at 500 Hz. Green dot indicates robot COM or human pelvis. Terminal cards use final-frame docking and last-second stability.'),BOOK)
        for j,s in enumerate(S):
            for f in range(s['frames']):
                im=image(room,A,s,f)
                if f in ([54,134,s['frames']-90,s['frames']-1] if j==0 else [s['frames']//2]):
                    im.save(O/f'{title}_{j}_{f}.jpg',quality=95,subsampling=0)
                movie.append(im)
        movie.close()
    finally:room.close()
def qc(title):
    p=BOOK/title
    v=read(p.with_suffix('.json'))
    assert read(p.with_suffix('.qc.json'))==verify(O/(title+'.mp4'),p)
    for a in v['inputs'][:4]:assert sha(T/a['audit'])==a['metrics']['aux_sha']
    assert len(set(a['metrics']['reset_sha256'] for a in v['inputs'][:4]))==1
    for shot in v['shots']:
        if 'human' in shot:
            assert all(abs(s/120-f/25)<=1/240+1e-12 for f,s in enumerate(shot['samples']))
        if shot.get('end_cards'):
            assert shot['valid_frames']==[(v['inputs'][k]['ticks']+1)//2 for k in shot['columns']]
    print(title,'verified',v['duration'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=2188000)
    p.add_argument('--title',default='Stride')
    p.add_argument('--check',action='store_true')
    p.add_argument('--brief',action='store_true')
    p.add_argument('--layout',action='store_true')
    args=p.parse_args()
    if args.check:qc(args.title)
    else:make(args.seed,args.title,args.brief,args.layout)
