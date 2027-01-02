"""Two continuous, time-matched physics excerpts. No matching based on contact times."""
from original import *
from PIL import ImageDraw,ImageFont
import imageio_ffmpeg as ff
import os,subprocess
ffbin=ff.get_ffmpeg_exe()
def font(face,n):
    return ImageFont.truetype(os.path.join(os.environ['WINDIR'],'Fonts',face),n)
zh=font('msyh.ttc',26);small=font('msyh.ttc',19);digits=font('consola.ttf',23);tag=font('segoeuib.ttf',26)
ink='#e7edf2';ice='#a6c8e1';warm='#ffbf71';back='#0b1119'
def label(draw,xy,s,ft=zh,tint=ink):
    draw.text(xy,s,font=ft,fill=tint,anchor='lm')
def chart(d,b,x,t,field,scale,col,base):
    pts=[(x+round(i*649/(len(field)-1)),base-45*float(v)/scale) for i,v in enumerate(field)]
    d.line((x,base,x+649,base),fill='#34404c',width=1)
    d.line(pts,fill='#374755',width=2)
    if t>0:d.line(pts[:t+1],fill=col,width=3)
    d.line((pts[t][0],base+3,pts[t][0],base-50),fill='#91abbc',width=1)
    d.ellipse((pts[t][0]-3,pts[t][1]-3,pts[t][0]+3,pts[t][1]+3),fill=col)
def run():
    takes=[dict(np.load(F/f)) for f in ['reference213.npz','take.npz']]
    m,d,mon,feet,x,y=config(scenario:=json.loads(str(takes[1]['scenario'])))
    assert json.loads(str(takes[0]['scenario']))==scenario
    m.vis.global_.offwidth=960;m.vis.global_.offheight=817
    m.vis.quality.offsamples=4
    m.vis.headlight.ambient[:]=(.405,.42,.44);m.vis.headlight.diffuse[:]=(.48,.48,.495)
    m.geom_rgba[m.geom('floor').id]=(.122,.156,.205,1.)
    bulbs=[m.geom('cab_lamp_'+str(j)).id for j in range(4)]
    eye=np.array([-.855,-1.42,1.217]);look=np.array([-.14,-.025,1.006])
    def unit(x):return x/np.linalg.norm(x)
    fw=unit(look-eye);up=unit(np.cross(np.cross(fw,[0,0,1]),fw))
    w,h=960,804
    ids=np.arange(336,616);ticks=94+ids*2
    out=F/'Contact_AB.mp4'
    cmd=[ffbin,'-nostdin','-y','-v','error','-xerror','-f','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r','25','-i','pipe:0','-an','-c:v','libx264','-threads','3','-preset','fast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    ready=[]
    for z in takes:
        v=np.linalg.norm(np.diff(z['wrists'][:,1],axis=0),axis=1)/.02
        ready.append((v[ticks-1],np.array([z['contacts2'][k*10-19:k*10+1].max() for k in ticks])))
    assert np.array_equal(takes[0]['qpos'][:805],takes[1]['qpos'][:805])
    try:
        with mj.Renderer(m,height=h,width=w) as r:
            for n,(i,k) in enumerate(zip(ids,ticks)):
                pic=Image.new('RGB',(1920,1080),back);draw=ImageDraw.Draw(pic)
                for j,z in enumerate(takes):
                    o=j*w;col=warm if j else ice
                    d.qpos[:]=z['qpos'][k];d.qvel[:]=z['qvel'][k];mj.mj_fwdPosition(m,d)
                    on=z['power2'][k*10,1]
                    m.geom_rgba[bulbs]=[1.,.73,.22,1.] if on else [.16,.21,.24,1.]
                    cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.distance=1.3;cam.lookat[:]=look+[x,y,0.]
                    r.update_scene(d,cam)
                    for c in r.scene.camera:
                        c.pos[:]=eye+[x,y,0.];c.forward[:]=fw;c.up[:]=up;c.orthographic=0
                        c.frustum_center=0.;c.frustum_width=0.;c.frustum_near=.025;c.frustum_far=60.
                        c.frustum_top=.025*math.tan(math.radians(16.2));c.frustum_bottom=-c.frustum_top
                    pic.paste(Image.fromarray(r.render()),(o,82))
                    label(draw,(o+30,40),'II' if j else 'I',tag,col)
                    label(draw,(o+78,40),'精修版    /    平滑抬臂与接触减速' if j else '原版    /    P2.1.3')
                    label(draw,(o+668,40),'已复电' if on else '未复电',small,warm if on else '#93a5b6')
                    label(draw,(o+817,40),f'{i/25:05.2f} s',digits)
                    v,force=ready[j]
                    for yy,nm,data,cap,unitname in [(940,'右腕速度',v,3,'m/s'),(1025,'接触峰力',force,7,'N')]:
                        label(draw,(o+31,yy),nm,small)
                        chart(draw,0,o+141,n,data,cap,col,yy+19)
                        label(draw,(o+819,yy),f'{data[n]:.2f} {unitname}',digits,col)
                draw.line((959,0,959,1080),fill='#304154',width=2)
                if i in (356,365,395,499,533):pic.save(F/f'ab_{i}.jpg',quality=94)
                proc.stdin.write(pic.tobytes())
    finally:
        proc.stdin.close();code=proc.wait()
    assert code==0
    raw=subprocess.check_output([ffbin,'-v','error','-xerror','-i',str(out),'-vf','scale=192:108','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    assert len(raw)==len(ids)*192*108*3
    save(F/'ab.json',dict(frames=len(ids),film_frames=[336,615],fps=25,seconds=len(ids)/25,eye=eye,target=look,source=[sha(F/k) for k in ['reference213.npz','take.npz']],sha256=sha(out),contact='Maximum of monitor door and lever loads over the preceding 40ms',wrist='3D wrist body origin difference over previous 20 ms',muted=True))
if __name__=='__main__':run()
