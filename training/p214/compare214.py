"""P2.1.4 | Offline render of measured 50 Hz poses; 25 fps with a shared clock.
No visual pose adjustment, trajectory interpolation, contact retiming or substitute hand.
"""
from pathlib import Path
from functools import lru_cache
import os,sys,math,json,hashlib,subprocess as sp,argparse
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff

P=Path(__file__).resolve().parent
T=P.parent
sys.path.insert(0,str(T))
from hand214 import world,BASE as BASE_DIR,DIGITS
OUT=P/'video'
OUT.mkdir(exist_ok=True)
BASE=BASE_DIR/'take.npz'
FF=ff.get_ffmpeg_exe()
H=808;W=960
BG='#0D141D';PALE='#F4F6FA';SUB='#A8B8C8';GRID='#2A3947'
ICE='#9BCFFA';MINT='#69E6CA';OCHRE='#FFBA72'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,x):Path(f).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2,default=lambda v:v.tolist()),encoding='utf8')
def read(f):return json.loads(Path(f).read_text('utf8'))
def unit(v):return np.array(v,float)/np.linalg.norm(v)
def ease(x):
    x=max(0.,min(1.,x));return x*x*(3-2*x)
@lru_cache(None)
def face(name,n):
    return ImageFont.truetype(os.path.join(os.environ.get('WINDIR','C:/Windows'),'Fonts',name),n)
def tx(d,x,y,s,n,c=PALE,fmt='zh',a='lm'):
    ft={'zh':'msyh.ttc','heavy':'msyhbd.ttc','eng':'segoeuib.ttf','num':'consola.ttf','reg':'segoeui.ttf'}[fmt]
    d.text((x,y),s,font=face(ft,n),anchor=a,fill=c)

def anchor(m):return m.body('cabinet').pos.copy()
def imported(p,old=False,demo=False):
    with np.load(p) as z:a=dict(z)
    sc=json.loads(str(a['scenario'])) if 'scenario' in a else None
    m=world(old=old,case=sc)[0]
    return Session(p,m,a,demo)
def read_old():return imported(BASE,True)
class Session:
    def __init__(self,path,model,data,demo=False):
        self.path=path;self.m=model;self.d=mj.MjData(model)
        self.z=data;self.q=data['qpos'];self.v=data['qvel']
        self.clock=np.arange(len(self.q))*.02
        assert self.q.shape==(len(self.clock),model.nq)
        assert self.v.shape==(len(self.clock),model.nv)
        assert np.isfinite(self.q).all() and np.isfinite(self.v).all()
        if 'time' in data:np.testing.assert_allclose(data['time'],self.clock,atol=1e-6,rtol=0.)
        self.anchor=anchor(model)
        self.stat=dict(file=path.resolve().relative_to(T.parent).as_posix(),sha256=sha(path),nq=model.nq,nu=model.nu,
            frames50=len(self.q),time_step=float(model.opt.timestep),anchor=self.anchor)
        self.r=None;self.demo=demo
        if demo:
            self.anchor=np.zeros(3)
            self.on=np.zeros(len(self.q)*10,bool)
            return
        self.contact=data['contacts2']
        self.on=data['power2'][:,1].astype(bool)
        self.device=data['device2']
        assert len(self.on)==len(self.contact)==len(self.device)==10*(len(self.q)-1)+1
        ids=[model.joint(k).qposadr[0] for k in ['door','lever']]
        np.testing.assert_allclose(self.q[:,ids],self.device[::10,:2],atol=1e-7)
        self.digits=data.get('grip2')
        self.opposed_ms=None
        evidence=P/'checks'/path.stem/'trace.npz'
        if self.digits is not None and evidence.exists():
            audit=read(evidence.with_name('summary.json'))
            assert audit['sha256']==self.stat['sha256'] and audit['qpos_max_error']<1e-8
            with np.load(evidence) as a:
                idx=list(a['columns']).index('opposed')
                np.testing.assert_allclose(a['finger_N'],self.digits,atol=1.e-7)
                self.opposed_ms=2*np.cumsum(a['signals'][:,idx]>0,dtype=np.int64)
            assert abs(self.opposed_ms[-1]-audit['total_opposed_s']*1000)<.001
            self.stat.update(opposition_file=evidence.relative_to(T.parent).as_posix(),
                opposition_sha256=sha(evidence),opposition_ms=int(self.opposed_ms[-1]),
                opposition_method='2 ms times cumulative samples with a simultaneous opposing pair per audit214.py. No inference from windowed channel peaks.')
        if self.digits is not None:
            assert self.digits.shape==(len(self.on),5)
            assert np.all(np.isfinite(self.digits)) and np.min(self.digits)>=-1.e-7
        assert np.all(np.isfinite(self.contact)) and np.min(self.contact)>=-1.e-7
        self.stat.update(power_on=float(np.argmax(self.on)*.002) if self.on.any() else None,
          door_peak_N=float(self.contact[:,0].max()),paddle_peak_N=float(self.contact[:,1].max()))
    def display(self,width=W,height=H):
        m=self.m
        m.vis.global_.offwidth=width;m.vis.global_.offheight=height
        m.vis.quality.offsamples=4;m.vis.quality.shadowsize=3072
        m.vis.headlight.ambient[:]=(.413,.448,.484)
        m.vis.headlight.diffuse[:]=(.28,.285,.3)
        m.vis.headlight.specular[:]=(.075,.075,.08)
        m.vis.map.shadowclip=.358;m.vis.map.fogstart=2.5;m.vis.map.fogend=6.
        m.geom_rgba[m.geom('floor').id]=(.12,.156,.20,1.)
        self.bulbs=[m.geom('cab_lamp_'+str(j)).id for j in range(4)]
        self.r=mj.Renderer(m,height=height,width=width)
    def close(self):
        if self.r is not None:self.r.close()
    def stage(self,sc):
        for i,(v,c) in enumerate([((.74 if self.demo else -.77,-.73,1.5),(.63,.59,.51)),((.3,1.2,.76),(.28,.4,.545))]):
            li=sc.lights[sc.nlight];sc.nlight+=1
            li.type=mj.mjtLightType.mjLIGHT_DIRECTIONAL
            li.headlight=0;li.castshadow=int(i==0)
            li.pos[:]=self.anchor+np.array([-.22,0.,.78])+unit(v)*2.1
            li.dir[:]=-unit(v)
            li.attenuation[:]=(1.,0.,0.);li.cutoff=180;li.exponent=0
            li.ambient[:]=0;li.diffuse[:]=c;li.specular[:]=np.array(c)*.57
        li=sc.lights[sc.nlight];sc.nlight+=1
        li.type=mj.mjtLightType.mjLIGHT_DIRECTIONAL
        li.headlight=0;li.castshadow=0
        li.pos[:]=self.anchor+np.array([.7,-.5,-.6]);li.dir[:]=unit([-.7,.5,.6])
        li.attenuation[:]=(1.,0.,0.);li.cutoff=180;li.exponent=0
        li.ambient[:]=0;li.diffuse[:]=(.31,.325,.357);li.specular[:]=(.14,.16,.19)
        if not self.demo:
            li.dir[:]=unit([-.2,1.,.42]);li.diffuse[:]=(.235,.249,.264);li.specular[:]=(.27,.27,.27)
        def box(c,s,col):
            g=sc.geoms[sc.ngeom]
            mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_BOX,np.array(s),self.anchor+c,np.eye(3).ravel(),np.array([*col,1.],np.float32))
            g.specular=.03;g.shininess=.03;sc.ngeom+=1
        box([0.,3.2,2.],[7.,.05,2.],(.17,.228,.282))
        if self.demo:
            box([-3.6,0,2.],[.05,4.,2.],(.165,.239,.302))
            box([0.,-3.2,2.],[7.,.05,2.],(.167,.222,.275))
            box([0.,0,4.],[7.,7.,.01],(.25,.34,.427))
        for z in (.044,.14):box([0.,3.144,z],[7.,.006,.003],(.265,.32,.392))
        for j in range(-6,6):
            box([j*.51,0,.0002],[.0018,3.1,.00015],(.179,.218,.254))
            box([0,j*.51,.0002],[4.,.0018,.00015],(.179,.218,.254))
    def draw(self,k,cam):
        eye,look,fov=cam
        self.d.qpos[:]=self.q[k];self.d.qvel[:]=self.v[k]
        mj.mj_fwdPosition(self.m,self.d)
        self.m.geom_rgba[self.bulbs]=[1.,.718,.24,1.] if self.on[k*10] else [.128,.202,.25,1.]
        ctrl=mj.MjvCamera();mj.mjv_defaultCamera(ctrl)
        ctrl.lookat[:]=self.anchor+look;ctrl.distance=np.linalg.norm(eye-look)
        self.r.update_scene(self.d,ctrl)
        sc=self.r.scene;self.stage(sc)
        fw=unit(look-eye);up=unit(np.cross(np.cross(fw,[0.,0.,1.]),fw))
        for c in sc.camera:
            c.pos[:]=self.anchor+eye;c.forward[:]=fw;c.up[:]=up
            c.orthographic=0;c.frustum_center=0.;c.frustum_width=0.
            c.frustum_near=.018;c.frustum_far=30.
            c.frustum_top=.018*math.tan(math.radians(fov*.5));c.frustum_bottom=-c.frustum_top
        return Image.fromarray(self.r.render())
def camera(t):
    if t<16.2:
        u=ease((t-12.4)/3.8)
        cam=([-1.62+.31*u,-2.28+.19*u,1.13+.12*u],[-.35+.19*u,0,.765+.025*u],39.-1.2*u)
    elif t<17.34:
        u=(t-16.2)/1.14
        cam=([-.85+.08*u,-1.28+.078*u,1.232],[-.148,0,.988+.034*u],34.-2*u)
    elif t<19.69:
        u=(t-17.34)/2.35
        cam=([-.36+.089*u,-.536-.064*u,1.06+.048*u],[.005,-.049,1.045+.02*u],29.+u)
    elif t<20.32:
        u=ease((t-19.69)/.63)
        cam=([-.398+.014*u,-.553-.008*u,1.089-.023*u],[.006+.012*u,-.026,.986-.02*u],31.-2.*u)
    elif t<22.36:
        u=ease((t-20.32)/2.04)
        cam=([.107+.046*u,-.324,.961-.013*u],[.056+.036*u,-.042,.951-.014*u],43.+u*3)
    elif t<23.54:
        u=ease((t-22.36)/1.18)
        cam=([-.284-.086*u,-.608-.09*u,1.046+.031*u],[.05-.073*u,-.026,.956+.01*u],29.+4.*u)
    elif t<24.75:
        u=(t-23.54)/1.21
        cam=([-.82-.18*u,-1.305-.19*u,1.16],[-.135,-.015,.969-.042*u],34.+4*u)
    else:cam=([-1.32,-2.28,1.265],[-.16,0,.78],40.)
    return np.array(cam[0]),np.array(cam[1]),cam[2]

def tests(seq):
    base=read_old()
    pic=Image.new('RGB',(3*394,round(394*H/W)*math.ceil(len(seq)/3)),BG)
    try:
        base.display()
        for i,t in enumerate(seq):
            thumb=base.draw(round(50*t),camera(t)).resize((394,round(394*H/W)),Image.Resampling.LANCZOS)
            tx(ImageDraw.Draw(thumb),8,15,'%.2f'%t,15,PALE,'num')
            pic.paste(thumb,(i%3*394,i//3*thumb.height))
    finally:base.close()
    pic.save(OUT/'layout.jpg',quality=95)

def card(d,x,y,t,c):
    d.rounded_rectangle((x,y-20,x+46,y+20),radius=7,fill=c)
    tx(d,x+23,y-2,t,22,BG,'eng','mm')
def head(d,x,j,on,t):
    tint=(ICE,MINT)[j]
    card(d,x+33,42,'AB'[j],tint)
    tx(d,x+99,42,('固定手','五指灵巧手')[j],30,PALE,'heavy')
    tx(d,x+(217 if not j else 274),43,('掌缘推压','10 个独立指关节')[j],23,SUB)
    d.ellipse((x+648,37,x+659,48),fill=OCHRE if on else '#607588')
    tx(d,x+670,43,'已复电' if on else '未复电',22,OCHRE if on else SUB)
    tx(d,x+927,43,f'{t:05.2f} s',25,PALE,'num','rm')
def data_panel(d,x,s,k,j):
    tint=(ICE,MINT)[j]
    # 20 simulation steps are exactly 40 ms. No forward-looking smoothing.
    q=10*k
    window=s.contact[max(q-19,0):q+1,:2]
    values=window.max(0)
    if s.digits is None:
        vals=np.array([values[1]])
        headers=['掌缘']
    else:
        vals=s.digits[max(q-19,0):q+1].max(0)
        headers=['拇指','食指','中指','无名指','小指']
    a=84+H
    for i,col in enumerate(['门板','拨杆']):
        ix=x+29+153*i
        tx(d,ix,a+34,col+'峰力',22,SUB)
        tx(d,ix,a+87,f'{values[i]:.2f}',33,tint if values[i]>.005 else PALE,'num')
        tx(d,ix+99,a+88,'N',20,SUB,'eng')
    d.line((x+322,a+22,x+322,a+106),fill=GRID,width=2)
    tx(d,x+346,a+35,'拨杆角度',21,SUB)
    theta=float(np.rad2deg(s.device[q,1]))
    tx(d,x+346,a+84,'%.1f°'%max(0.,theta),25,PALE,'num')
    width=445/len(headers)
    for i,(title,v) in enumerate(zip(headers,vals)):
        pos=x+474+round(width*i)
        active=v>=.005
        c=tint if active else SUB
        tx(d,pos+width*.5,a+35,title,21,c,'zh','mm')
        tx(d,pos+width*.5,a+80,'%.2f'%v,24,c,'num','mm')
        d.rounded_rectangle((pos+7,a+101,pos+width-7,a+105),radius=2,fill=tint if active else GRID)
    return dict(k=k,device_deg=np.rad2deg(s.device[q]),on=bool(s.on[q]),peaks_N=values,paddle_peak_per_channel_N=vals)
def frame_footer(d):
    d.line((31,1022,1888,1022),fill=GRID,width=1)
    tx(d,33,1050,'ASTERIA',21,PALE,'eng')
    tx(d,143,1050,'/    G1   +   P2.1.4',21,SUB,'reg')
    tx(d,960,1050,'近 40 ms 法向力峰值（N）    ·    右侧分指读数仅统计拨板接触',19,SUB,'zh','mm')
    tx(d,1885,1050,'MuJoCo     /     1×     25 fps',21,SUB,'reg','rm')
def panel_pair(sessions,k,cam):
    t=k*.02
    pic=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(pic)
    info=dict(clock_s=t,control_tick=k,step_2ms=10*k,camera=cam,panels=[])
    for j,s in enumerate(sessions):
        x=W*j
        if k>=len(s.q):
            head(d,x,j,bool(s.on[-1]),s.clock[-1])
            tx(d,x+480,448,'本侧回合已结束',32,SUB,'heavy','mm')
            tx(d,x+480,506,'%.2f s'%s.clock[-1],23,PALE,'num','mm')
            info['panels'].append(None)
            continue
        pic.paste(s.draw(k,cam),(x,84))
        head(d,x,j,bool(s.on[10*k]),t)
        telemetry=data_panel(d,x,s,k,j)
        if s.opposed_ms is not None:
            q=10*k;ms=int(s.opposed_ms[q])
            color=MINT if ms>s.opposed_ms[max(0,q-20)] else SUB
            tx(d,x+545,43,f'累计对向 {ms} ms',19,color,'zh','mm')
            telemetry['opposed_ms']=ms
        info['panels'].append(telemetry)
    d.line((960,2,960,1004),fill=GRID,width=2)
    frame_footer(d)
    return pic,info

def preview(source):
    left=read_old();right=imported(source) if source else None
    try:
        left.display()
        if right:right.display()
        for tm in ([16.46,18.2,20.32,20.84,21.28,21.68,22.08,23.2] if right else [18.2,21.68]):
            k=round(tm*50)
            if right is None:
                pic=Image.new('RGB',(W,1080),BG);d=ImageDraw.Draw(pic)
                pic.paste(left.draw(k,camera(tm)),(0,84));head(d,0,0,bool(left.on[10*k]),tm);data_panel(d,0,left,k,0)
                tx(d,32,1050,'ASTERIA   /   MuJoCo   •   Layout preview   /   baseline only',19,SUB,'reg')
            else:
                pic,info=panel_pair([left,right],k,camera(tm))
            pic.save(OUT/('preview_%d.jpg'%k),quality=95,subsampling=0)
    finally:
        left.close()
        if right:right.close()

class Movie:
    def __init__(self,key,recordings,fps=25):
        self.fps=fps
        self.name=key; self.dest=OUT/(key+'.mp4')
        self.staging=OUT/(key+'.working.mp4')
        self.frames=[];self.thumbs=[]
        self.inputs=[s.stat for s in recordings]
        self.cmd=[FF,'-nostdin','-v','error','-xerror','-y','-f','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r',str(fps),'-i','pipe:0','-an','-filter_threads','1','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-threads','3','-g','50','-crf','14','-preset','fast','-movflags','+faststart',str(self.staging)]
    def __enter__(self):
        self.child=sp.Popen(self.cmd,stdin=sp.PIPE)
        return self
    def append(self,pic,stats):
        assert pic.size==(1920,1080)
        self.frames.append(stats);self.child.stdin.write(pic.tobytes())
        self.thumbs.append(np.asarray(pic.resize((160,90),Image.Resampling.BOX)))
        if len(self.frames)%100==0:print(self.name,len(self.frames),flush=True)
    def __exit__(self,typ,val,tb):
        self.child.stdin.close();rc=self.child.wait()
        if typ is not None:return False
        assert rc==0,rc
        self.staging.replace(self.dest)
        total=len(self.frames)
        write(OUT/(self.name+'.json'),dict(inputs=self.inputs,frames=self.frames,n=total,seconds=total/self.fps,
            fps=self.fps,model_file_sha256=sha(P/'hand214.py'),script_sha256=sha(Path(__file__)),mujoco=mj.__version__,
            pitch='Every measured 50 Hz pose, no time warp.' if self.fps==50 else 'All 50 Hz poses sampled on even ticks. Left and right use the same t from episode start. No time warp.',
            force='Current normal forces per finger, N. Curves from the 500 Hz log. Opposing contact from simultaneous 2 ms measurements.' if self.fps==50 else 'Maxima by channel in preceding 20 physical ticks (40 ms), in N. Not simultaneous values or proof of grasp.',
            media_sha256=sha(self.dest)))
        np.savez_compressed(OUT/(self.name+'.npz'),reference=np.array(self.thumbs))
        verify(self.name)
def verify(key):
    meta=read(OUT/(key+'.json'));file=OUT/(key+'.mp4')
    assert sha(file)==meta['media_sha256']
    for source in meta['inputs']:
        assert sha(T.parent/source['file'])==source['sha256']
        if 'opposition_file' in source:assert sha(T.parent/source['opposition_file'])==source['opposition_sha256']
    n=meta['n'];assert n==len(meta['frames'])
    fps=meta['fps'];assert fps in (25,50)
    tsec=meta['seconds'];assert tsec==n/fps
    tick=np.array([f['control_tick'] for f in meta['frames']])
    assert (np.diff(tick)==50//fps).all()
    assert np.allclose(tick*.02,[f['clock_s'] for f in meta['frames']])
    proc=sp.run([FF,'-nostdin','-hide_banner','-i',str(file)],capture_output=True)
    s=proc.stderr.decode('utf8','ignore')
    for word in ('1920x1080',f'{fps} fps','Video: h264','yuv420p','bt709',f'Duration: 00:{int(tsec//60):02d}:{tsec%60:05.2f}'):
        assert word in s,(word,s)
    target=np.load(OUT/(key+'.npz'))['reference']
    raw=sp.check_output([FF,'-v','error','-xerror','-threads','2','-i',str(file),'-an','-filter_threads','1','-vf','scale=160:90:flags=area:in_color_matrix=bt709:out_range=full','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    video=np.frombuffer(raw,np.uint8).reshape(-1,90,160,3)
    assert video.shape==target.shape==(n,90,160,3)
    delta=np.abs(video.astype(np.int16)-target).mean(axis=(1,2,3))
    assert delta.max()<4.
    assert video.mean(axis=(1,2,3)).min()>12
    report=dict(frames=n,fps=fps,seconds=tsec,regular_ticks=True,tick_stride=50//fps,sha256=sha(file),max_error=float(delta.max()),mean_error=float(delta.mean()),decode='H.264 / yuv420p / BT709, 1920x1080')
    print(key,report,flush=True);write(OUT/(key+'.qc.json'),report)
def comparison(source):
    sessions=[read_old(),imported(source)]
    assert np.allclose(sessions[0].anchor,sessions[1].anchor)
    assert sessions[1].digits is not None and sessions[1].opposed_ms is not None, 'Run audit214.py for the selected take first.'
    keys=[620,834,902,988,1042,1056,1064,1066,1104,1124,1158,1242,1298]
    steps=range(620,max(len(s.q) for s in sessions)-1,2)
    try:
        for s in sessions:s.display()
        with Movie('Contact214',sessions) as film:
            for k in steps:
                pic,info=panel_pair(sessions,k,camera(k*.02))
                if k in keys:pic.save(OUT/f'Contact214_{k}.jpg',quality=94,subsampling=0)
                film.append(pic,info)
    finally:
        for s in sessions:s.close()

FINGERS=['拇指','食指','中指','无名指','小指']
def demo_cam(s,k,j):
    if k<70:
        u=ease(k/70)
        if j==0:return np.array([1.42,-1.92,1.25]),np.array([.05,-.04,.722]),40.
        return np.array([.386,-1.112+.32*u,.916+.07*u]),np.array([.098+.112*u,-.20,.704+.19*u]),32.-6*u
    wrist=s.z['wrist'][k];rot=s.z['wristmat'][k].reshape(3,3)
    target=wrist+rot@[.118,.0,-.027]
    eye=target+rot@([.281,-.073,.256] if j==0 else [.132,-.354,-.077])
    return eye,target,32.6 if j==0 else 29.3
def demoframe(s,k):
    pic=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(pic)
    phase=str(s.z['phase'][k]);x=phase.split('_')[0]
    idx=list(DIGITS).index(x) if x in DIGITS else None
    if idx is None:task={'lift':'抬臂准备','opposition':'五指对合','release':'舒展复位'}[phase]
    else:task=FINGERS[idx]+{'base':'近端关节','tip':'远端关节'}.get(phase.split('_')[-1],'屈伸')
    tx(d,32,42,'ASTERIA',29,PALE,'eng')
    tx(d,189,43,'/    G1 灵巧手    ·    分指控制',25,SUB)
    tx(d,960,41,task,31,MINT,'heavy','mm')
    tx(d,1887,42,f'MuJoCo     /     1×     {k*.02:05.2f} s',24,SUB,'num','rm')
    cams=[]
    for j in range(2):
        cam=demo_cam(s,k,j);cams.append(cam)
        pic.paste(s.draw(k,cam),(W*j,84))
    d.line((960,84,960,891),fill=GRID,width=2)
    theta=s.q[k,36:46].reshape(5,2)
    tx(d,30,923,'实测关节角',22,SUB)
    tx(d,30,977,'近端',22,ICE)
    tx(d,30,1034,'远端',22,MINT)
    for j,nm in enumerate(FINGERS):
        x0=212+336*j
        active=idx==j or phase=='opposition'
        if active:d.rounded_rectangle((x0-17,904,x0+300,1062),radius=10,fill='#17323B')
        tx(d,x0,923,nm,23,PALE if not active else MINT,'heavy')
        for col in [0,1]:
            angle=round(np.rad2deg(theta[j,col]),1)
            y=977+57*col
            tint=ICE if col==0 else MINT
            d.line((x0,y,x0+192,y),fill='#34495C',width=5)
            d.line((x0+64,y-11,x0+64,y+11),fill=SUB,width=1)
            u=x0+64+round(angle*1.58)
            d.line((x0+64,y,u,y),fill=tint,width=5)
            d.ellipse((u-5,y-5,u+5,y+5),fill=tint)
            tx(d,x0+286,y,f'{angle+0.:.1f}°',23,tint,'num','rm')
    return pic,dict(clock_s=.02*k,control_tick=k,phase=phase,angles_rad=theta,camera=cams)
def demo(source,sample):
    s=imported(source,demo=True)
    isolation=source.stem=='isolation'
    name='Joint214' if isolation else 'Fingers214'
    keys=[40,108,182,252,322,392,472] if not isolation else [122,200,320,540]
    try:
        s.display()
        if sample:
            montage=Image.new('RGB',(1350,380*((len(keys)+1)//2)),BG)
            for j,k in enumerate(keys):
                pic,info=demoframe(s,k)
                montage.paste(pic.resize((675,380)),(675*(j%2),380*(j//2)))
            montage.save(OUT/(name+'_preview.jpg'),quality=95,subsampling=0)
            return
        with Movie(name,[s]) as film:
            for k in range(0,len(s.q)-1,2):
                pic,info=demoframe(s,k)
                if k in keys:pic.save(OUT/f'{name}_{k}.jpg',quality=95,subsampling=0)
                film.append(pic,info)
    finally:s.close()

def macro(source,sample):
    s=imported(source)
    assert s.opposed_ms is not None
    keys=[980,1025,1062,1080,1110,1130,1194]
    try:
        s.display(1280,996)
        if sample:
            for k in keys:
                pic,info=closeup(s,k)
                pic.save(OUT/f'macro_{k}.jpg',quality=95,subsampling=0)
            return
        with Movie('Macro214',[s],50) as film:
            for k in range(970,1210):
                pic,info=closeup(s,k)
                if k in keys:pic.save(OUT/f'Macro214_{k}.jpg',quality=95,subsampling=0)
                film.append(pic,info)
    finally:s.close()

def closeup(s,k):
    t=.02*k;q=k*10
    if t<20.32:
        u=ease((t-19.4)/.92)
        cam=np.array([-.37+.19*u,-.557+.101*u,1.044-.075*u]),np.array([-.005+.046*u,-.026,.987-.032*u]),30.-u
    elif t<22.24:
        u=ease((t-20.32)/1.92)
        cam=np.array([.078+.065*u,-.324,.967-.023*u]),np.array([.062+.033*u,-.028,.956-.014*u]),37.+5*u
    else:
        u=ease((t-22.24)/1.96)
        cam=np.array([-.302-.36*u,-.554-.451*u,1.042+.179*u]),np.array([.046-.064*u,-.029,.946+.134*u]),28.+3*u
    pic=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(pic)
    pic.paste(s.draw(k,cam),(0,84))
    tx(d,37,40,'ASTERIA',29,PALE,'eng')
    tx(d,202,42,'/    P2.1.4    ·    G1 灵巧手',25,SUB)
    tx(d,1241,42,'MuJoCo     /     1×     50 fps',23,SUB,'reg','rm')
    tx(d,1320,42,'拨板接触',27,PALE,'heavy')
    tx(d,1878,42,f'{t:05.2f} s',27,PALE,'num','rm')
    d.line((1318,84,1878,84),fill=GRID,width=1)
    states=['拨杆角度','累计对向接触','供电状态']
    total=int(s.opposed_ms[q]);on=bool(s.on[q])
    values=[f'{np.rad2deg(s.device[q,1]):.1f}°',f'{total} ms','已复电' if on else '未复电']
    tint=[PALE,MINT if s.opposed_ms[q]>s.opposed_ms[q-10] else PALE,OCHRE if on else SUB]
    for j,(name,z,c) in enumerate(zip(states,values,tint)):
        x=[1320,1508,1745][j]
        tx(d,x,132,name,23,SUB);tx(d,x,190,z,30,c,'heavy' if j==2 else 'num')
    d.line((1320,241,1878,241),fill=GRID,width=1)
    tx(d,1320,287,'各指法向力',25,PALE,'heavy')
    tx(d,1878,287,'过去 2 秒   /   最新值',21,SUB,'zh','rm')
    XX=np.linspace(1321,1877,1001);joints=s.digits[q-1000:q+1]
    high=max(2.0,math.ceil(s.digits.max()*2.)*.5)
    for j,name in enumerate(FINGERS):
        y=355+j*131
        active=s.digits[q,j]>.005
        c=MINT if j==0 else ICE if j in (1,2) else OCHRE
        tx(d,1320,y,name,23,c if active else SUB)
        tx(d,1878,y,f'{s.digits[q,j]:.3f} N',24,c if active else SUB,'num','rm')
        d.line((1320,y+83,1878,y+83),fill=GRID,width=2)
        for x in [1321,1460,1599,1738,1877]:
            d.line((x,y+27,x,y+83),fill=GRID,width=1)
        ys=y+82-55*joints[:,j]/high
        points=[(int(x),int(z)) for x,z in zip(XX,ys)]
        d.line(points,fill=c if joints[:,j].max()>.005 else '#42576B',width=2)
        if active:d.ellipse((1872,ys[-1]-5,1882,ys[-1]+5),fill=c)
    d.line((1320,996,1878,996),fill=GRID,width=1)
    tx(d,1320,1036,f'统一量程  0 – {high:.1f} N     ·     采样间隔  2 ms',21,SUB)
    return pic,dict(clock_s=t,control_tick=k,step_2ms=q,camera=cam,opposed_ms=total,
        force_N=s.digits[q],paddle_rad=s.device[q,1],on=on)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--source',type=Path,default=None)
    p.add_argument('--verify',type=str)
    p.add_argument('--demo',action='store_true')
    p.add_argument('--macro',action='store_true')
    p.add_argument('--layout',action='store_true')
    a=p.parse_args()
    if a.verify:verify(a.verify)
    elif a.layout:tests([12.4,15.2,16.5,17.36,18.12,19.65,19.7,21.3,22.8,23.52,24.4,26.0])
    elif a.macro:macro(a.source or P/'run/take.npz',a.preview)
    elif a.demo:demo(a.source or P/'digits/demo.npz',a.preview)
    elif a.preview:preview(a.source)
    else:comparison(a.source or P/'run/take.npz')
