"""P2.1.5 | Offline render of measured 50 Hz poses; 25 or 50 fps with a shared clock.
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
from hand215 import world,DIGITS
from p214.hand214 import world as world214
CENTER=math.atan(.015/.056)
FINGERS=['拇指','食指','中指','无名指','小指']
OUT=P/'video'
OUT.mkdir(exist_ok=True)
BASE=T/'p214/run/take.npz'
FF=ff.get_ffmpeg_exe()
H=786;W=960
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
def imported(p,old=False):
    with np.load(p) as z:a=dict(z)
    sc=json.loads(str(a['scenario'])) if 'scenario' in a else None
    m=(world214 if old else world)(case=sc)[0]
    return Session(p,m,a,old)
def read_old():return imported(BASE,True)
class Session:
    def __init__(self,path,model,data,old=False):
        self.path=path;self.m=model;self.d=mj.MjData(model)
        assert (model.nq,model.nu)==((48,39) if old else (50,35)), 'Only the frozen P214 or Inspire DFQ G1 is allowed.'
        if not old:
            assert model.geom('dex_thumb_3').id>=0 and model.geom('dex_index_1').id>=0
            assert model.jnt_qposadr[-14]==36
        self.z=data;self.q=data['qpos'];self.v=data['qvel']
        self.clock=np.arange(len(self.q))*.02
        assert self.q.shape==(len(self.clock),model.nq)
        assert self.v.shape==(len(self.clock),model.nv)
        assert np.isfinite(self.q).all() and np.isfinite(self.v).all()
        if 'time' in data:np.testing.assert_allclose(data['time'],self.clock,atol=1e-6,rtol=0.)
        self.anchor=anchor(model)
        self.stat=dict(file=path.resolve().relative_to(T.parent).as_posix(),sha256=sha(path),nq=model.nq,nu=model.nu,
            frames50=len(self.q),time_step=float(model.opt.timestep),anchor=self.anchor)
        self.r=None;self.old=old
        if not self.old:
            paths=[P/'DFQ/g1.urdf',*sorted((P/'DFQ/meshes').glob('*.STL'))]
            assert len(paths)>=14
            self.stat['dfq_assets']={p.relative_to(T.parent).as_posix():sha(p) for p in paths}
            self.stat['prototype']='Unitree G1 with Inspire Hand DFQ, right, 12 joints and 6 actuators'
        self.contact=data['contacts2']
        self.on=data['power2'][:,1].astype(bool)
        self.device=data['device2']
        assert len(self.on)==len(self.contact)==len(self.device)==10*(len(self.q)-1)+1
        ids=[model.joint(k).qposadr[0] for k in ['door','lever']]
        np.testing.assert_allclose(self.q[:,ids],self.device[::10,:2],atol=1e-7)
        self.digits=data.get('grip2')
        self.evidence=P/'checks'/('p214' if old else path.stem)/'trace.npz'
        self.load_trace()
        if self.digits is not None:
            assert self.digits.shape==(len(self.on),5)
            assert np.all(np.isfinite(self.digits)) and np.min(self.digits)>=-1.e-7
        assert np.all(np.isfinite(self.contact)) and np.min(self.contact)>=-1.e-7
        self.stat.update(power_on=float(np.argmax(self.on)*.002) if self.on.any() else None,
          door_peak_N=float(self.contact[:,0].max()),paddle_peak_N=float(self.contact[:,1].max()))
    def load_trace(self):
        self.mask=np.zeros(len(self.on),dtype=np.uint8)
        self.center=int(np.argmax(self.device[:,1]>=CENTER)) if any(self.device[:,1]>=CENTER) else -1
        self.held=False
        self.verified=False
        self.wrist_opp=None if self.old else self.q[:,36]
        if not self.evidence.exists():
            return
        audit=read(self.evidence.with_name('summary.json'))
        assert audit['sha256']==self.stat['sha256'] and audit['qpos_max_error']<1e-8
        with np.load(self.evidence) as a:
            np.testing.assert_allclose(a['finger_N'],self.digits,atol=1.e-7)
            self.mask=a['thumb_mask']
            assert len(self.mask)==len(self.on)
        assert audit['center']['tick']==(self.center if self.center>0 else None)
        self.held=bool(audit['held_over_center'])
        self.verified=True
        self.stat.update(opposition_file=self.evidence.relative_to(T.parent).as_posix(),
            opposition_sha256=sha(self.evidence),opposition_summary_sha256=sha(self.evidence.with_name('summary.json')),opposition_ms=int(2*np.count_nonzero(self.mask)),
            opposed_at_center=bool(self.mask[self.center]) if self.center>0 else False,
            held_over_center=self.held,crossing_tick=self.center,balance_angle_rad=CENTER,
            opposition_method='Simultaneous thumb/finger opposition at 2 ms resolution per audit215.py. Held-over-center is the separate audited test.')
    def display(self,width=W,height=H):
        m=self.m
        m.vis.global_.offwidth=width;m.vis.global_.offheight=height
        m.vis.quality.offsamples=4;m.vis.quality.shadowsize=3072
        m.vis.headlight.ambient[:]=(.338,.370,.406)
        m.vis.headlight.diffuse[:]=(.21,.216,.23)
        m.vis.headlight.specular[:]=(.058,.058,.060)
        m.vis.map.shadowclip=.358;m.vis.map.fogstart=2.5;m.vis.map.fogend=6.
        m.geom_rgba[m.geom('floor').id]=(.12,.156,.20,1.)
        # Keep factory all-white shells out of 8-bit clipping. Display-only neutral reflectance.
        for i in range(m.ngeom):
            name=m.geom(i).name
            if name.startswith('dex_') or name in ('right_palm','panel','clamshell','cap_1','cap_-1'):
                if min(m.geom_rgba[i,:3])>.75:m.geom_rgba[i,:3]*=.81
        self.bulbs=[m.geom('cab_lamp_'+str(j)).id for j in range(4)]
        self.r=mj.Renderer(m,height=height,width=width)
    def close(self):
        if self.r is not None:self.r.close()
    def stage(self,sc):
        for i,(v,c) in enumerate([((-.77,-.73,1.5),(.425,.392,.341)),((.3,1.2,.76),(.21,.312,.438))]):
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
        li.dir[:]=unit([-.2,1.,.42]);li.diffuse[:]=(.155,.168,.19);li.specular[:]=(.13,.13,.13)
        def box(c,s,col):
            g=sc.geoms[sc.ngeom]
            mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_BOX,np.array(s),self.anchor+c,np.eye(3).ravel(),np.array([*col,1.],np.float32))
            g.specular=.03;g.shininess=.03;sc.ngeom+=1
        box([0.,3.2,2.],[7.,.05,2.],(.17,.228,.282))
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
        cam=([.101+.056*u,-.324,.972-.028*u],[.053+.048*u,-.042,.951-.018*u],43.+u*3)
    elif t<23.54:
        u=ease((t-22.36)/1.18)
        cam=([-.284-.086*u,-.608-.09*u,1.046+.031*u],[.05-.073*u,-.026,.956+.01*u],29.+4.*u)
    elif t<24.75:
        u=(t-23.54)/1.21
        cam=([-.82-.18*u,-1.305-.19*u,1.16],[-.135,-.015,.969-.042*u],34.+4*u)
    else:cam=([-1.32,-2.28,1.265],[-.16,0,.78],40.)
    return np.array(cam[0]),np.array(cam[1]),cam[2]



def card(d,x,y,t,c):
    d.rounded_rectangle((x,y-20,x+46,y+20),radius=7,fill=c)
    tx(d,x+23,y-2,t,22,BG,'eng','mm')

def state(s,q):
    mask=int(s.mask[q]);chg=s.center
    # Instantaneous opposition and audited crossing are different measures.
    pair='拇指 + '+'零一二三四'[mask.bit_count()]+'指' if mask else '未对夹'
    if mask==4:pair='拇 + 无名指'
    if mask==8:pair='拇 + 小指'
    if mask==1:pair='拇 + 食指'
    if mask==2:pair='拇 + 中指'
    passed=chg>0 and q>=chg
    phase='已过挡' if passed else '待过挡'
    if passed and q-chg>=10:
        phase='对夹过挡' if s.held else '过挡未持续夹持'
    if not s.verified:pair='复核中';phase='已过挡' if passed else '待过挡'
    return pair,phase,passed

def gauge(d,x,y,w,theta,tint,labels=False):
    line=x+round(w*CENTER/.545)
    x2=x+round(w*np.clip(theta/.545,0,1))
    d.rounded_rectangle((x,y-4,x+w,y+4),radius=4,fill='#334757')
    if x2-x>=6:d.rounded_rectangle((x,y-4,x2,y+4),radius=4,fill=tint)
    d.line((line,y-15,line,y+15),fill=OCHRE,width=3)
    d.ellipse((x2-6,y-6,x2+6,y+6),fill=tint)
    if labels:
        tx(d,x,y+31,'0°',19,SUB,'num')
        tx(d,x+w,y+31,'31.2°',19,SUB,'num','rm')
        tx(d,line,y+33,'15°  过挡',18,OCHRE,'zh','mm')

def data_panel(d,x,s,k,j):
    q=10*k;tint=(ICE,MINT)[j]
    pair,phase,passed=state(s,q)
    ang=float(s.device[q,1]);values=s.digits[q]
    t=.02*k
    card(d,x+33,42,'AB'[j],tint)
    tx(d,x+100,40,'P2.1.4' if s.old else 'P2.1.5',32,PALE,'eng')
    tx(d,x+232,43,'自建五指手' if s.old else 'Inspire DFQ',23,SUB)
    tx(d,x+496,43,phase,23,tint if passed else SUB,'heavy' if passed else 'zh','mm')
    d.ellipse((x+648,37,x+659,48),fill=OCHRE if s.on[q] else '#607588')
    tx(d,x+670,43,'已复电' if s.on[q] else '未复电',22,OCHRE if s.on[q] else SUB)
    tx(d,x+927,43,f'{t:05.2f} s',25,PALE,'num','rm')
    y=84+H
    tx(d,x+32,y+43,'拨杆',23,SUB)
    tx(d,x+292,y+43,f'{max(0.,np.rad2deg(ang)):.1f}°',29,tint,'num','rm')
    gauge(d,x+36,y+83,250,ang,tint,True)
    d.line((x+325,y+20,x+325,y+128),fill=GRID,width=2)
    tx(d,x+357,y+43,'对夹',23,SUB)
    tx(d,x+357,y+96,pair,23,tint if s.mask[q] else SUB,'heavy' if s.mask[q] else 'zh')
    width=404/5
    for i,(name,v) in enumerate(zip(FINGERS,values)):
        pos=x+530+round(width*i)
        active=v>=.065
        c=tint if active else SUB
        tx(d,pos+width*.5,y+41,name,20,c,'zh','mm')
        tx(d,pos+width*.5,y+89,'%.2f'%v,24,c,'num','mm')
        d.line((pos+9,y+112,pos+width-9,y+112),fill=GRID,width=4)
        if v>.005:d.line((pos+9,y+112,pos+9+(width-18)*min(1.,v/s.ylim),y+112),fill=tint,width=4)
    return dict(k=k,device_deg=np.rad2deg(s.device[q]),on=bool(s.on[q]),force_N=values,
        thumb_mask=int(s.mask[q]),phase=phase,crossed=passed,pair=pair,opposition_rad=float(s.q[k,36]) if not s.old else None)

def panel_pair(sessions,k,cam):
    t=k*.02
    pic=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(pic)
    info=dict(clock_s=t,control_tick=k,step_2ms=10*k,camera=cam,panels=[])
    for j,s in enumerate(sessions):
        x=W*j
        if k>=len(s.q):
            tx(d,x+480,474,'本侧回合结束',29,SUB,'heavy','mm')
            tx(d,x+480,526,'%.2f s'%s.clock[-1],25,SUB,'num','mm')
            info['panels'].append(None)
            continue
        pic.paste(s.draw(k,cam),(x,84))
        info['panels'].append(data_panel(d,x,s,k,j))
    if len(sessions)==1:
        tx(d,1440,475,'待拍摄',32,SUB,'heavy','mm')
    d.line((959,4,959,1013),fill=GRID,width=2)
    d.line((31,1022,1888,1022),fill=GRID,width=1)
    tx(d,33,1050,'ASTERIA',21,PALE,'eng')
    tx(d,143,1050,'/    G1',21,SUB,'reg')
    tx(d,960,1050,'同一仿真时刻    ·    拨板分指法向力（N）    ·    橙线标记机械过挡角',19,SUB,'zh','mm')
    tx(d,1885,1050,'MuJoCo     /     1×     25 fps',21,SUB,'reg','rm')
    return pic,info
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
            fps=self.fps,model_file_sha256=sha(P/'hand215.py'),baseline_model_sha256=sha(T/'p214/hand214.py'),script_sha256=sha(Path(__file__)),mujoco=mj.__version__,
            pitch='Every measured 50 Hz pose, no time warp.' if self.fps==50 else 'All 50 Hz poses sampled on even ticks. Left and right use the same t from episode start. No time warp.',
            force='Current normal forces per finger, N. Curves from the 500 Hz log. Opposing contact from simultaneous 2 ms measurements.' if self.fps==50 else 'Current normal forces per finger in N, without smoothing. The independent 2 ms audit defines thumb contact and continuity.',
            media_sha256=sha(self.dest)))
        np.savez_compressed(OUT/(self.name+'.npz'),reference=np.array(self.thumbs))
        verify(self.name)
def verify(key):
    meta=read(OUT/(key+'.json'));file=OUT/(key+'.mp4')
    assert sha(file)==meta['media_sha256']
    assert sha(P/'hand215.py')==meta['model_file_sha256'] and sha(T/'p214/hand214.py')==meta['baseline_model_sha256']
    assert sha(Path(__file__))==meta['script_sha256']
    for source in meta['inputs']:
        assert sha(T.parent/source['file'])==source['sha256']
        for src,h in source.get('dfq_assets',{}).items():assert sha(T.parent/src)==h
        if 'opposition_file' in source:
            fn=T.parent/source['opposition_file']
            assert sha(fn)==source['opposition_sha256'] and sha(fn.with_name('summary.json'))==source['opposition_summary_sha256']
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

def closeup(s,k):
    t=.02*k;q=k*10
    if t<20.32:
        u=ease((t-19.4)/.92)
        cam=np.array([-.37+.189*u,-.557+.10*u,1.044-.075*u]),np.array([-.005+.046*u,-.026,.987-.032*u]),30.-u
    elif t<22.36:
        u=ease((t-20.32)/2.04)
        cam=np.array([.084+.077*u,-.324,.968-.027*u]),np.array([.052+.047*u,-.031,.956-.020*u]),38.+5*u
    else:
        u=ease((t-22.36)/1.84)
        cam=np.array([-.302-.36*u,-.554-.451*u,1.042+.179*u]),np.array([.046-.064*u,-.029,.946+.134*u]),28.+3*u
    # Downward inspection camera records the palm, four fingers and rocker in the same exact tick.
    center=np.array([.074,-.055,.983])
    overhead=np.array([.066,-.139,1.112]),center,81.
    pic=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(pic)
    pic.paste(s.draw(k,cam),(0,84))
    inset=s.draw(k,overhead).resize((640,498),Image.Resampling.LANCZOS)
    pic.paste(inset.crop((0,73,640,425)),(1280,84))
    d.line((1279,84,1279,1080),fill=GRID,width=2)
    tx(d,37,40,'ASTERIA',29,PALE,'eng')
    tx(d,201,42,'/    P2.1.4    ·    自建五指手' if s.old else '/    P2.1.5    ·    Inspire DFQ    /    右手',25,SUB)
    tx(d,1241,42,'MuJoCo     /     1×     50 fps',23,SUB,'reg','rm')
    tx(d,1310,42,'同步俯视',25,PALE,'heavy')
    tx(d,1884,42,f'{t:05.2f} s',27,PALE,'num','rm')
    mask=int(s.mask[q]);on=bool(s.on[q])
    pair,phase,passed=state(s,q)
    tx(d,1312,479,phase,25,MINT if passed else PALE,'heavy')
    tx(d,1599,479,pair,22,MINT if mask else SUB,'zh','mm')
    tx(d,1884,479,'已复电' if on else '未复电',22,OCHRE if on else SUB,'zh','rm')
    angle=float(s.device[q,1])
    tx(d,1312,537,'拨杆',21,SUB)
    tx(d,1470,537,f'{max(0.,np.rad2deg(angle)):.1f}°',24,PALE,'num','rm')
    gauge(d,1512,537,366,angle,MINT,True)
    tx(d,1312,576,'拇指轴',20,SUB)
    tx(d,1470,576,'%.1f°'%np.rad2deg(s.q[k,36]) if not s.old else '–',23,ICE,'num','rm')
    d.line((1312,609,1882,609),fill=GRID,width=1)
    loaded=int(np.count_nonzero(s.digits[q]>=.065))
    tx(d,1312,644,f'承载 {loaded} / 5',21,PALE,'heavy')
    tx(d,1586,644,'近 2 秒',20,SUB,'zh','mm')
    tx(d,1880,644,'当前值',20,SUB,'zh','rm')
    xx=np.linspace(1405,1763,1001);joints=s.digits[q-1000:q+1]
    for j,name in enumerate(FINGERS):
        y=698+j*68
        active=s.digits[q,j]>=.065
        c=MINT if j==0 else ICE if j in (1,2) else OCHRE
        tx(d,1312,y,name,22,c if active else SUB)
        tx(d,1884,y,f'{s.digits[q,j]:.3f} N',22,c if active else SUB,'num','rm')
        d.line((1405,y+20,1763,y+20),fill=GRID,width=2)
        for x in [1405,1495,1584,1674,1763]:d.line((x,y-20,x,y+20),fill=GRID,width=1)
        ys=y+20-42*joints[:,j]/s.ylim
        points=[(int(x),int(z)) for x,z in zip(xx,ys)]
        d.line(points,fill=c if joints[:,j].max()>.005 else '#42576B',width=2)
        if s.center>0 and q-1000<=s.center<=q:
            mark=round(xx[1000+s.center-q])
            d.line((mark,y-23,mark,y+20),fill=OCHRE,width=2)
        if active:d.ellipse((1759,ys[-1]-4,1767,ys[-1]+4),fill=c)
    d.line((1312,1011,1882,1011),fill=GRID,width=1)
    tx(d,1312,1044,f'拨板法向力     /     0 – {s.ylim:.1f} N',20,SUB)
    tx(d,1880,1044,'橙线  /  过挡',20,OCHRE,'zh','rm')
    return pic,dict(clock_s=t,control_tick=k,step_2ms=q,camera=cam,overhead=overhead,
        force_N=s.digits[q],paddle_rad=angle,on=on,thumb_mask=mask,phase=phase,pair=pair,loaded_fingers=loaded,
        opposition_rad=float(s.q[k,36]) if not s.old else None)

def render(source,macro=False,preview=False):
    sessions=[imported(source) if source else read_old()]
    if not macro and source:sessions.insert(0,read_old())
    name='Macro215' if macro else 'Contact215'
    size=(1280,996) if macro else (W,H)
    hz=50 if macro else 25
    allsteps=range(970,1210) if macro else range(620,max(len(o.q) for o in sessions)-1,2)
    keys=[980,1025,1062,1080,1090,1110,1130,1194] if macro else [620,834,902,988,1042,1056,1064,1066,1088,1104,1124,1158,1242,1298]
    crossing=sessions[-1].center
    if crossing>0:
        mark=int(math.ceil(crossing/(500/hz))*(50//hz))
        keys.extend([mark-4,mark,mark+2,mark+4,mark+8])
    if not preview:
        assert source is not None and all(o.verified for o in sessions)
        assert all(np.allclose(o.anchor,sessions[0].anchor) for o in sessions)
    cap=max(2.,math.ceil(max(o.digits.max() for o in sessions)*2)*.5)
    def frame(k):return closeup(sessions[0],k) if macro else panel_pair(sessions,k,camera(.02*k))
    try:
        for o in sessions:
            o.display(*size);o.ylim=cap;o.stat['chart_max_N']=cap
        if preview:
            for k in ([1025,1062,1088,1110] if macro else [902,1064,1088,1158]):
                pic,info=frame(k);pic.save(OUT/(name+f'_preview_{k}.jpg'),quality=95,subsampling=0)
            return
        with Movie(name,sessions,hz) as film:
            for k in allsteps:
                pic,info=frame(k)
                if k in keys:pic.save(OUT/(name+f'_{k}.jpg'),quality=95,subsampling=0)
                film.append(pic,info)
    finally:
        for o in sessions:o.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--source',type=Path,default=P/'clean/final.npz')
    p.add_argument('--verify',type=str)
    p.add_argument('--macro',action='store_true')
    p.add_argument('--both',action='store_true')
    a=p.parse_args()
    if a.verify:verify(a.verify)
    else:
        src=a.source if a.source.exists() or not a.preview else None
        if a.both:render(src,False,a.preview);render(src,True,a.preview)
        else:render(src,a.macro,a.preview)
