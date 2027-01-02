"""Same work command, free or blocked hinge. Both takes replayed at wall time, no poses padded."""
from twins import P,A,B,read,put,sha
import math,sys,json,os,subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from arm.audit import origin
import imageio_ffmpeg as ff
import mujoco as mj
FF=ff.get_ffmpeg_exe()
N=454
W=910;H=684
V=P/'Interlock.mp4';C=P/'video.json'
TEXT='#e3edf3';MUTED='#a0b4c3';GOLD='#ffc073';BLUE='#8bd9ee'
@lru_cache(30)
def font(face,size):return ImageFont.truetype(str(Path(os.getenv('WINDIR','C:/Windows'))/'Fonts'/face),size)
def unit(v):return v/np.linalg.norm(v)
def draw(f,r,m,d,x,y,streams,bulbs):
    canvas=Image.new('RGB',(1920,1080),'#0b1118')
    pen=ImageDraw.Draw(canvas)
    def txt(x,y,t,px=26,c=TEXT,face='msyh.ttc',anchor='lm'):
        pen.text((x,y),t,font=font(face,px),fill=c,anchor=anchor)
    txt(42,50,'FIRST LIGHT',32,BLUE,'GOTHIC.TTF')
    txt(282,50,'机构对照    /    同一控制器，同一起点，仅改变拨杆锁止状态',28)
    txt(1877,50,f'MuJoCo    ·    1.0×     {f/25:05.2f} s',28,MUTED,'consola.ttf','rm')
    pen.line((42,93,1878,93),fill='#304052')
    t=20*f
    if 226<=f<394:
        eye=np.array([x-.585,y-.682,1.183]);look=np.array([x-.023,y-.013,1.027]);fov=31.3
    else:
        anchor=min(x-.056,.24+max(0.,f/25-.57)*.379)
        eye=np.array([anchor-.52,-2.264,1.136]);look=np.array([anchor,0.,.73]);fov=41.
    fw=unit(look-eye);rt=unit(np.cross(fw,[0.,0.,1.]));up=np.cross(rt,fw)
    for k,a in enumerate(streams):
        xx=42+k*(W+16)
        active=bool(a['power2'][t,1]);color=BLUE if not k else GOLD
        txt(xx,138,['A    正常拨杆','B    拨杆锁止'][k],32,color,'msyhbd.ttc')
        txt(xx+W-40,138,'已复电' if active else '未通电',29,GOLD if active else MUTED,'msyhbd.ttc','rm')
        d.qpos[:]=a['qpos'][2*f];d.qvel[:]=a['qvel'][2*f];mj.mj_fwdPosition(m,d)
        m.geom_rgba[bulbs]=[1.,.69,.13,1.] if active else [.14,.21,.23,1.]
        cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.distance=1.4;cam.lookat[:]=look
        r.update_scene(d,cam)
        for c in r.scene.camera:
            c.pos[:]=eye;c.forward[:]=fw;c.up[:]=up;c.orthographic=0;c.frustum_center=0.;c.frustum_width=0.
            c.frustum_near=.02;c.frustum_far=45.;c.frustum_top=.02*math.tan(math.radians(fov*.5));c.frustum_bottom=-c.frustum_top
        canvas.paste(Image.fromarray(r.render()),(xx,182))
        vals=[*np.degrees(a['device2'][t]),np.max(a['contacts2'][:t+1,1])]
        for j,(name,v) in enumerate(zip(['门角','杆角','拨杆峰值力'],vals)):
            left=xx+int(j*W/3)
            txt(left,910,name,23,MUTED)
            txt(left,958,f'{max(0.,v):.2f}'+(' N' if j==2 else '°'),39,color if j>0 else TEXT,'consola.ttf')
    pen.line((42,1012,1878,1012),fill='#304052')
    txt(42,1046,'实测法向力取截至当前的峰值。复电要求已开门、有效触杆，且杆位和角速度连续达标 140 毫秒。',23,MUTED)
    txt(1878,1046,'P2.0   /   2016010',24,MUTED,'consola.ttf','rm')
    return canvas
def verify():
    short=subprocess.check_output([FF,'-v','error','-xerror','-threads','3','-i',str(V),'-vf','scale=96:54','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    z=np.frombuffer(short,np.uint8).reshape(-1,54,96,3)
    # Downsampling 20:1 can reduce the brightest 1 px characters below mid-grey.
    assert len(z)==N and np.all(z.mean(axis=(1,2,3))>18) and z.max(axis=(1,2,3)).min()>100
    for k in (slice(3,45),slice(50,92)):
        assert np.min(z[:,10:43,k].std(axis=(1,2,3)))>8
    src=np.asarray(Image.open(P/'pair.jpg').resize((96,54),Image.Resampling.BOX),dtype=float)
    assert abs(src-z[368]).mean()<6
    assert np.abs(z[370,10:43,3:45].astype(float)-z[370,10:43,50:92]).mean()>4
    return dict(frames=N,fps=25,duration=N/25,sha256=sha(V),sources=[sha(A),sha(B)],cameras='identical per tick, close-up frames 226 through 393 inclusive',record='pair.json')
def main():
    if '--check' in sys.argv:
        v=verify();assert read(C)==v;print('Verified',v);return
    pair=read(P/'pair.json');streams=[]
    for path,trial in zip((A,B),pair['traces']):
        assert sha(path)==trial['source_sha256']
        with np.load(path) as z:streams.append({key:z[key] for key in ('qpos','qvel','power2','device2','contacts2')})
    case=pair['case'].copy();case['locked']=False
    # Both hinge variants use the exact same mesh. Rendering replays measured poses only.
    m,d,feet,x=origin(case);y=case['side']-.120
    m.vis.global_.offwidth=W;m.vis.global_.offheight=H
    m.vis.quality.offsamples=4;m.vis.quality.shadowsize=1024
    m.vis.headlight.ambient[:]=(.33,.35,.39)
    m.vis.headlight.diffuse[:]=(.44,.44,.45)
    m.geom_rgba[m.geom('floor').id]=(.155,.196,.25,1.)
    bulbs=[m.geom('cab_lamp_'+str(j)).id for j in range(4)]
    with mj.Renderer(m,width=W,height=H) as r:
        def frame(i):return draw(i,r,m,d,x,y,streams,bulbs)
        if '--sample' in sys.argv:
            for i in (55,192,275,368,445):frame(i).save(P/f'check_{i}.jpg',quality=95)
            return
        enc=subprocess.Popen([FF,'-hide_banner','-loglevel','error','-nostdin','-y','-f','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r','25','-i','pipe:0','-an','-vf','scale=out_color_matrix=bt709,format=yuv420p','-colorspace','bt709','-c:v','libx264','-threads','3','-crf','15','-preset','veryfast','-movflags','+faststart',str(V)],stdin=subprocess.PIPE)
        try:
            for i in range(N):
                im=frame(i);enc.stdin.write(im.tobytes())
                if i==368:im.save(P/'pair.jpg',quality=95,subsampling=0)
                if i%100==0:print('Frame',i,flush=True)
        finally:
            enc.stdin.close();assert enc.wait()==0
    value=verify();put(C,value);print(value)
if __name__=='__main__':main()
