"""Original controller states and capture frames only. Two real-time views of approach and stop."""
from pathlib import Path
import sys,os,math,json,hashlib,subprocess
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
from functools import lru_cache
P=Path(__file__).resolve().parent;T=P.parent;G=P/'run/release';O=P/'film'
sys.path.insert(0,str(T))
from p20.arm.audit import origin
from p19.film_data import HUMAN_BONES
O.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text('utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def npz(path):
    with np.load(path) as a:return dict(a)
def smooth(x,n=10):
    return np.convolve(np.pad(x,n,mode='edge'),np.ones(2*n+1)/(2*n+1),'valid')
def norm(x):return x/np.linalg.norm(x)
def sat(t):return max(0.,min(1.,t))
@lru_cache(64)
def font(px,bold=False,num=False):
    face='consola.ttf' if num else 'msyhbd.ttc' if bold else 'msyh.ttc'
    return ImageFont.truetype(str(Path(os.getenv('WINDIR','C:/Windows'))/'Fonts'/face),px)
FG='#edf3f7';GRAY='#a8bed2';MINT='#70ebd0';AMBER='#ffbf79';BLUE='#a9caff'
INK=[BLUE,MINT,AMBER];BG='#09131d'
def text(d,x,y,s,px=26,c=FG,b=False,num=False,anc='lm'):
    d.text((x,y),s,fill=c,font=font(px,b,num),anchor=anc)
SP=mj.mjtGeom.mjGEOM_SPHERE;CP=mj.mjtGeom.mjGEOM_CAPSULE;BOX=mj.mjtGeom.mjGEOM_BOX
class View:
    def __init__(self,case,w,h):
        self.w=w;self.h=h
        m,d,_,self.x=origin(case);self.m=m;self.d=d;self.y=case['side']-.12
        m.vis.global_.offwidth=w;m.vis.global_.offheight=h
        m.vis.quality.offsamples=4;m.vis.quality.shadowsize=1024
        m.vis.headlight.ambient[:]=(.56,.60,.64)
        m.vis.headlight.diffuse[:]=(.49,.49,.50)
        m.vis.headlight.specular[:]=(.20,.21,.24)
        m.vis.map.fogstart=10;m.vis.map.fogend=20
        self.bulbs=[m.geom(f'cab_lamp_{j}').id for j in range(4)]
        for j in range(m.ngeom):
            if m.geom(j).name.startswith('cab_'):m.geom_group[j]=4
        m.geom_group[m.geom('floor').id]=5
        self.opt=mj.MjvOption();self.opt.geomgroup[:]=[0,0,1,0,1,0]
        self.cam=mj.MjvCamera();mj.mjv_defaultCamera(self.cam)
        self.r=mj.Renderer(m,width=w,height=h,max_geom=1400)
        self.scene=self.r.scene
    def add(self,k,sz,pt,c):
        sc=self.scene;i=sc.ngeom;sc.ngeom+=1;obj=sc.geoms[i]
        mj.mjv_initGeom(obj,k,np.array(sz,float),np.array(pt,float),np.eye(3).ravel(),np.array(c,np.float32))
        return obj
    def studio(self,anchor):
        x,y=anchor[:2]
        self.add(BOX,[14,14,.004],[x,y,-.005],(.101,.143,.191,1))
        for i in range(-11,12):
            a=int(2*x)*.5+i*.5
            c=(.17,.239,.291,1.) if (i+int(2*x))%2==0 else (.132,.184,.232,1.)
            self.add(BOX,[.002,6,.0004],[a,0.,-.0003],(.172,.222,.27,1))
            self.add(BOX,[6,.002,.0004],[x,i*.5,-.0003],c)
        self.add(BOX,[11,.04,3.5],[x,5,3.48],(.175,.249,.336,1))
        self.add(BOX,[.04,10,3.5],[x-5,0,3.48],(.265,.326,.394,1))
        self.add(BOX,[.04,10,5.5],[x+7,0,5.48],(.155,.222,.307,1.))
        self.add(BOX,[12,.04,4.5],[x,-7,4.48],(.125,.196,.268,1.))
        for y0 in [.08,.115,1.45]:
            col=(.17,.25,.32,1.) if y0!=1.45 else (.098,.14,.19,1.)
            self.add(BOX,[10,.006,.006],[x,4.95,y0],col)
            self.add(BOX,[.006,9,.006],[x-4.95,0,y0],col)
    def human(self,pts):
        for a,b in HUMAN_BONES:
            col=(.75,.81,.89,1.) if a==0 or b in (9,10,11,14) else (.24,.64,.95,1.) if b in (2,3,4,12,13) else (.98,.53,.22,1.)
            obj=self.add(CP,[0]*3,[0]*3,col)
            mj.mjv_connector(obj,CP,.058 if b==9 else .038 if b in (2,3,6,7) else .027,pts[a],pts[b])
        for j,p in enumerate(pts):
            col=(.88,.88,.85,1.) if j in (0,9,10) else (.31,.77,1.,1) if j in (1,2,3,4,11,12,13) else (1.,.61,.22,1.)
            self.add(SP,[.105 if j==10 else .054 if j in (0,9) else .038,0,0],p,col)
    def get(self,a,i,cam,person=False,cabinet=True,marker=False):
        m,d=self.m,self.d
        if person:
            self.r.update_scene(d,self.cam,scene_option=self.opt);self.scene.ngeom=0
            pts=a['pts'][i];self.human(pts);com=pts[0]
        else:
            d.qpos[:]=a['qpos'][i];mj.mj_fwdPosition(m,d)
            self.opt.geomgroup[4]=int(cabinet)
            m.geom_rgba[self.bulbs]=[1.,.72,.15,1.] if a['power2'][10*i,1] else [.12,.17,.22,1.]
            self.r.update_scene(d,self.cam,scene_option=self.opt)
            com=a['com'][i]
        eye,aim,vf=cam
        fw=norm(aim-eye);rt=norm(np.cross(fw,[0,0,1.]));up=np.cross(rt,fw)
        self.studio(aim)
        scale=self.h*.5/math.tan(math.radians(vf*.5))
        def project(p):
            v=p-eye
            return np.array([self.w/2,self.h/2])+np.array([rt@v,-up@v])*scale/(fw@v)
        for c in self.scene.camera:
            c.pos[:]=eye;c.forward[:]=fw;c.up[:]=up;c.orthographic=0
            c.frustum_center=0.;c.frustum_width=0.;c.frustum_near=.015;c.frustum_far=50.
            c.frustum_top=.015*self.h/(2*scale);c.frustum_bottom=-c.frustum_top
        im=Image.fromarray(self.r.render())
        if marker:
            dr=ImageDraw.Draw(im)
            p=project(com);g=project([*com[:2],.018])
            for j in range(1,16,2):
                dr.line([tuple(p+(g-p)*t/16) for t in (j,j+1)],fill=MINT,width=2)
            for xx,yy in (p,g):
                dr.ellipse((xx-5,yy-5,xx+5,yy+5),fill=MINT,outline=BG,width=1)
        return im
    def close(self):self.r.close()
def angle(p,az,dist,elev,fov):
    a,b=np.radians([az,elev]);return p+dist*np.array([math.cos(a)*math.cos(b),math.sin(a)*math.cos(b),math.sin(b)]),p,fov
def human_data(key):
    p=(P/'human' if key.startswith(('18_','69_')) else T/'p18/rawhuman')/(key+'.npz')
    z=npz(p);pts=z['world'].copy()
    delta=pts[min(len(pts)-1,75),0,:2]-pts[0,0,:2]
    c,s=norm(delta)
    pts[:,:,:2]=pts[:,:,:2]@np.array([[c,-s],[s,c]])
    pts[:,:,2]+=.028-np.percentile(pts[:,[4,8],2],2)
    return dict(pts=pts,track=smooth(pts[:,0,0],27),path=p.relative_to(T).as_posix(),sha=sha(p))
def load(preview=False):
    if preview:
        g=P/'run/eval';data=read(g/'main.json');r=[next(r for r in data if r['tag']==tag and r['group']=='film') for tag in ['P20','fusion']]
        paths=[g/'traces'/row['trace'] for row in r]
    else:
        cfg=read(G/'movie.json')
        r=[cfg['old'],cfg['new']];paths=[G/'traces'/r[0]['trace'],G/'movie.npz']
        assert sha(paths[0])==r[0]['sha'] and sha(paths[1])==cfg['sha256']
    out=[]
    for path,row in zip(paths,r):
        a=npz(path);a['track']=smooth(a['qpos'][:,0],13);a['stats']=row;a['hash']=sha(path);out.append(a)
    return out,json.loads(str(out[0]['scenario']))
def head(d,idx,name,info):
    text(d,36,42,'ASTERIA',31,FG,True)
    text(d,207,43,'/   FIRST LIGHT     +     P2.0.1',23,GRAY)
    text(d,688,42,'0'+str(idx)+'    '+name,30,MINT,True)
    text(d,1880,44,info,22,GRAY,anc='rm')
    d.line((36,84,1884,84),fill='#2e4355')
def tri(r,A,key,f,idx,meta):
    h=human_data_cached(key)
    canvas=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(canvas)
    head(d,idx,['','行走与重心转移','减速与并步','走近与伸手'][idx],'原速   ×1.0     /     25 fps')
    col=['P2.0      原工作版','P2.0.1      融合控制','真人动捕      CMU '+key]
    ti=int(round(f*120/25))
    samples=[]
    for j,a in enumerate(A+[h]):
        person=j==2
        tick=ti if person else (68 if idx==1 else round(a['stats']['rest']*50)-(84 if idx==2 else 36))+2*f
        samples.append(tick)
        x=36+620*j
        text(d,x,121,col[j],26,INK[j],True)
        text(d,x+605,122,f'{tick/(120 if person else 50):.2f} s',23,GRAY,num=True,anc='rm')
        cx=a['track'][tick]
        cy=0 if not person else h['pts'][tick,0,1]
        # Independent tracking translations only. Same field of view within each robot row.
        for row in range(2):
            front=row==0
            z=.69 if not person else .90
            aim=np.array([cx+(.0 if front else .055),cy,z])
            cam=angle(aim,-16 if front else -102,3.18 if not person else 3.98,6.,29.7)
            im=r.get(a,tick,cam,person,cabinet=not front and idx!=1,marker=front)
            canvas.paste(im,(x,157+row*382))
    d=ImageDraw.Draw(canvas)
    for j,word in enumerate(['前视','右侧']):
        text(d,52,185+382*j,word,19,GRAY)
    for j,a in enumerate(A):
        u=a['stats']
        label=[None,f"巡航落脚间距    {u['step_cm']:.1f} cm",f"停稳时刻    {u['rest']:.2f} s",f"抬腕比停稳{'早' if u['lead']>0 else '晚'}    {abs(u['lead']):.2f} s"][idx]
        text(d,36+j*620,960,label,27,INK[j],True)
    text(d,1276,960,['','自然步行','走路后停下','走近握手'][idx]+'    /    120 Hz',26,AMBER,True)
    text(d,36,1033,'绿点标记机器人质心与真人骨盆。各列独立跟拍，原始速度与身高不同。',23,GRAY)
    text(d,1883,1033,['','按各自动作起点播放','两台 G1 的停稳时刻对齐','对齐停稳时刻，握手仅作抬臂参考'][idx],22,FG,anc='rm')
    meta.append([idx,f,*samples]);return canvas
human_data_cached=lru_cache(None)(human_data)
def dual(r,A,f,meta):
    canvas=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(canvas)
    tick=f*2;t=f/25.
    head(d,4,'同一起点 · 连续任务',f'原速   ×1.0      /      {t:05.2f} s      /      18.16 s')
    for j,a in enumerate(A):
        x=36+934*j;stats=a['stats'];active=a['power2'][tick*10,1]
        text(d,x,128,['P2.0    原工作版','P2.0.1    融合控制'][j],30,INK[j],True)
        text(d,x+912,128,'已复电' if active else '未通电',24,AMBER if active else GRAY,True,anc='rm')
        b=min(1.,max(0.,(t-7.5)/1.15));b=b*b*(3-2*b)
        c=min(1.,max(0.,(t-14.3)/1.3));c=c*c*(3-2*c)
        close=b*(1.-c)
        xx=.5*(A[0]['track'][tick]+A[1]['track'][tick])+.115
        target=np.array([xx+.135*close,-.035-.062*close,.696+.294*close])
        cam=angle(target,-97-28*close-16*c,3.1-1.55*close,8.+3.*close,31.)
        im=r.get(a,tick,cam)
        canvas.paste(im,(x,174))
        dr=ImageDraw.Draw(canvas)
        # Head view uses the measured torso frame. It is supplied for the viewer, not fed as RGB.
        if t<7.56:
            d0=r.d;k=r.m.body('torso_link').id;R=d0.xmat[k].reshape(3,3)
            eye=d0.xpos[k]+R@np.array([.114,0,.416])
            pov=r.get(a,tick,(eye,eye+R@np.array([1.,0.,0.]),88.))
            pov=pov.resize((240,164),Image.Resampling.LANCZOS)
            canvas.paste(pov,(x+17,192));dr.rectangle((x+17,192,x+256,355),outline='#8097ac')
            for l,h in [(-10,-3),(3,10)]:
                dr.line((x+137+l,274,x+137+h,274),fill=INK[j],width=2)
                dr.line((x+137,274+l,x+137,274+h),fill=INK[j],width=2)
            dr.rectangle((x+17,356,x+256,391),fill=BG)
            text(dr,x+137,373,'头部视角  /  仿真',18,GRAY,anc='mm')
        y=841
        for l,(key,label) in enumerate([('onset','抬腕'),('rest','停稳'),('door_contact','触门'),('power_on','复电')]):
            loc=x+234*l
            lit=t>=stats[key]
            col=INK[j] if lit else '#718699'
            if key=='power_on' and lit:col=AMBER
            text(dr,loc,y,label,22,col,True)
            text(dr,loc+63,y,f'{stats[key]:.2f} s',25,col,num=True)
        dr.line((x,900,x+910,900),fill='#253b4c',width=5)
        dr.line((x,900,x+910*t/18.16,900),fill=INK[j],width=5)
        for key in ['onset','rest','door_contact','power_on']:
            pos=x+910*stats[key]/18.16
            dr.line((pos,890,pos,910),fill=AMBER if key=='power_on' else FG,width=2)
        steps=sum(step[0]<=t for step in stats['steps_log'])
        text(dr,x,960,f"落脚    {steps:02d} 次",25)
        text(dr,x+229,960,f"右腕高度    {a['wrists'][tick,1,2]*100:.1f} cm",25)
        text(dr,x+910,960,f"拨杆    {max(0.,np.degrees(a['device2'][tick*10,1])):.1f}°",25,FG,anc='rm')
    text(d,36,1033,'同一场景与初态，从起步到收手连续播放。上方时间点随事件发生亮起。',22,GRAY)
    text(d,1880,1033,'MuJoCo    /    种子 2016010',22,GRAY,anc='rm')
    meta.append([4,f,tick,tick,None]);return canvas
def sample():
    A,c=load()
    for typ in (0,1):
        r=View(c,912,624) if typ else View(c,606,370)
        for i in ([45,151,175,225,317,414] if typ else [1,2,3]):
            pic=dual(r,A,i,[]) if typ else tri(r,A,['','08_04','16_33','18_02'][i],16,i,[])
            pic.resize((960,540),Image.Resampling.LANCZOS).save(O/f'test_{i}.jpg',quality=92)
        r.close()
if __name__=='__main__' and '--sample' in sys.argv:sample()
FF=ff.get_ffmpeg_exe()
FILM=O/'G1_Fusion.mp4'
CHECK=O/'qc.json'
def encode():
    A,c=load()
    out=O/'encode.mp4';meta=[];ref=[]
    cmd=[FF,'-y','-loglevel','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','25','-i','pipe:0','-an','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-threads','6','-crf','14','-g','50','-preset','fast','-movflags','+faststart',str(out)]
    child=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    def frame(im):
        i=len(ref)
        if i in (32,125,177,192,205,368,390,453,536,646):im.save(O/f'frame_{i:03d}.jpg',quality=96,subsampling=0)
        ref.append(np.asarray(im.resize((160,90),Image.Resampling.BOX)))
        child.stdin.write(im.tobytes())
        if i%100==0:print('frame',i,flush=True)
    try:
        r=View(c,606,370)
        for idx,(key,n) in enumerate([('08_04',100),('16_33',58),('18_02',62)],1):
            for i in range(n):frame(tri(r,A,key,i,idx,meta))
        r.close()
        r=View(c,912,624)
        for i in range(454):frame(dual(r,A,i,meta))
        r.close()
    finally:child.stdin.close();assert child.wait()==0
    assert len(ref)==len(meta)==674
    np.savez_compressed(O/'reference.npz',rgb=np.array(ref))
    info=dict(fps=25,frames=len(meta),simulation=[a['hash'] for a in A],human={k:human_data_cached(k)['sha'] for k in ('08_04','16_33','18_02')},columns=['section','local_frame','P20_control_tick','P201_control_tick','CMU_120hz_sample'],index=meta)
    (O/'sources.json').write_text(json.dumps(info,indent=1))
    stats=verify(out)
    out.replace(FILM);CHECK.write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)
def verify(movie):
    meta=read(O/'sources.json');A,_=load()
    assert [a['hash'] for a in A]==meta['simulation']
    for i,name in enumerate(('08_04','16_33','18_02',None),1):
        indices=[r for r in meta['index'] if r[0]==i]
        assert len(indices)==[100,58,62,454][i-1]
        if name:
            h=human_data_cached(name);assert h['sha']==meta['human'][name]
            assert all(r[4]==round(r[1]*120/25) and r[4]<len(h['pts']) for r in indices)
        assert all(np.diff([r[2] for r in indices])==2) and all(np.diff([r[3] for r in indices])==2)
        if i==4:assert all(r[2]==r[3]==2*r[1] for r in indices)
    info=subprocess.run([FF,'-hide_banner','-i',str(movie)],capture_output=True).stderr.decode('utf8','ignore')
    for k in ('26.96','1920x1080','25 fps','h264','yuv420p'):assert k in info
    raw=subprocess.check_output([FF,'-v','error','-xerror','-i',str(movie),'-vf','scale=160:90:flags=area:in_color_matrix=bt709:out_range=full','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    z=np.frombuffer(raw,np.uint8).reshape(-1,90,160,3)
    with np.load(O/'reference.npz') as a:ref=a['rgb']
    assert z.shape==ref.shape==(674,90,160,3)
    err=np.abs(z.astype(np.int16)-ref).mean((1,2,3));assert err.max()<4
    return dict(frames=len(z),seconds=len(z)/25,source_sha256=sha(O/'sources.json'),sha256=sha(movie),bytes=movie.stat().st_size,thumbnail_mae=float(err.mean()),worst_frame_mae=float(err.max()))
if __name__=='__main__':
    if '--check' in sys.argv:assert verify(FILM)==read(CHECK);print('Verified 674 frames')
    elif '--sample' not in sys.argv:encode()
