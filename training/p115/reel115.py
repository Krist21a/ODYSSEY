"""Two synchronized views of four recorded physical trajectories and original CMU skeletons."""
from pathlib import Path
import sys,os,math,json,hashlib,time,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
import mujoco as mj
BASE=Path(__file__).resolve().parent;TRAIN=BASE.parent
EV=BASE/'run/eval';OUT=BASE/'film'
sys.path[:0]=[str(TRAIN/'p19'),str(TRAIN/'p17e'),str(TRAIN)]
import cinema_stage as scene
W,H=366,388
scene.W=W;scene.H=H
from film_stage import Studio,GROUND,HUMAN_BONES,WHITE,CYAN,GOLD,SPHERE,CAPSULE
from film_data import human_record
COL=['#b6c9dc','#c2c8ef','#74e1cd','#76c6f1','#edbb77']
TAGS=['p113','transfer','p115','advance']
SUB=['P1.13    主版','P1.13    步态实验','P1.15    工作版','P1.15    高速实验']
F=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
from functools import lru_cache
@lru_cache(maxsize=20)
def font(size,bold=False,small=False):return ImageFont.truetype(str(F/('consola.ttf' if small else 'msyhbd.ttc' if bold else 'msyh.ttc')),size)
def label(draw,p,txt,size,fill='#dce8f0',bold=False,small=False,anchor='lm'):
    draw.text(p,txt,font=font(size,bold,small),fill=fill,anchor=anchor)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def smooth(v,n=13):
    pad=np.pad(v,n,mode='edge')
    return np.convolve(pad,np.ones(2*n+1)/(2*n+1),mode='valid')
PANEL_X=[32+i*372 for i in range(5)]
PANEL_Y=[136,530]
EXAMPLES=[('慢行',9581500,52,100,'08_04',0),('提高指令速度',9581518,52,100,'08_04',0),
          ('配电柜接近速度',9631500,100,100,'08_04',0),('减速与停稳',9631500,300,58,'16_33',0)]
def person(stage,pts):
    for a,b in HUMAN_BONES:
        col=WHITE if a==0 or b in (9,10,11,14) else CYAN if b in (2,3,4,12,13) else GOLD
        radius=.043 if (a,b)==(0,9) else .032 if b in (1,2,3,5,6,7) else .021
        rod=stage.add(CAPSULE,(0.,0.,0.),(0.,0.,0.),col)
        mj.mjv_connector(rod,CAPSULE,radius,pts[a],pts[b])
    for j,p in enumerate(pts):
        col=CYAN if j in (2,3,4,11,12,13) else GOLD if j in (6,7,8,14,15,16) else WHITE
        r=.098 if j==10 else .057 if j in (0,9) else .044 if j in (2,3,6,7) else .026 if j in (4,8) else .034
        stage.add(SPHERE,(r,0.,0.),p,col)
def view(stage,q,x,y,az,skeleton=None):
    cam=stage.cam;cam.azimuth=az;cam.elevation=-6.
    cam.distance=3.31 if skeleton is None else 3.79
    cam.lookat[:]=(x,y,.66 if skeleton is None else .81)
    if skeleton is None:
        stage.d.qpos[:]=q;mj.mj_fwdPosition(stage.model,stage.d)
        stage.r.update_scene(stage.d,cam,scene_option=stage.opt)
    else:
        stage.opt.geomgroup[2]=0
        stage.r.update_scene(stage.d,cam,scene_option=stage.opt)
        stage.opt.geomgroup[2]=1
    stage.floor(GROUND,cam)
    if skeleton is not None:person(stage,skeleton)
    return Image.fromarray(stage.r.render())
def decorate(case,id,items,ref):
    title,seed,begin,n,key,init=case
    canvas=Image.new('RGB',(1920,1080),'#090f19')
    d=ImageDraw.Draw(canvas)
    label(d,(32,37),'ASTERIA',29,'#f0f4f7',True)
    label(d,(208,39),'P1.15    /    步态与重心转移',24)
    label(d,(654,39),f'{id+1:02d}      {title}',26,COL[2],True)
    label(d,(1886,39),'×1.0    /    25 fps    /    MuJoCo + CMU',21,'#9fb4c6',anchor='rm')
    d.line((32,74,1888,74),fill='#2b3746')
    for k,(x,col) in enumerate(zip(PANEL_X,COL)):
        label(d,(x,108),SUB[k] if k<4 else 'CMU    '+key+'    真人动捕',21,col,True)
        if k<4:
            m=items[k]
            label(d,(x,955),f"{m['step_cm_cycle']:.1f} cm / 步       {m['spm']:.0f} 步 / 分",21,col)
            label(d,(x,995),f"全程终点误差    {m['error_cm']:.1f} cm",18,'#aabecf')
        else:
            if key=='08_04':
                label(d,(x,955),'69.8 cm / 步       91 步 / 分',21,col)
                label(d,(x,995),'原始慢走     1.06 m/s',18,'#aabecf')
            else:
                label(d,(x,955),'真人减速停步',21,col)
                label(d,(x,995),'独立动作     120 Hz',18,'#aabecf')
    d.line((32,1024,1888,1024),fill='#2b3746')
    label(d,(32,1050),'上排正面   ·   下排侧面      /      步长与步频为本回合运动段完整周期中位数，真人保留原始速度，各列独立跟拍。',18,'#95a9ba')
    return canvas
def main(test=False):
    OUT.mkdir(exist_ok=True)
    records=read(EV/'episodes.json')+read(EV/'approach.json')
    state=Studio();state.model.vis.quality.shadowsize=768
    name=OUT/'Gait115.mp4'
    proc=None;tic=time.perf_counter();f=0;shots=[]
    if not test:
        args=[ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','25','-i','pipe:0','-an','-vf','scale=out_color_matrix=bt709,format=yuv420p','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-c:v','libx264','-threads','3','-preset','veryfast','-crf','17','-movflags','+faststart',str(name)]
        proc=subprocess.Popen(args,stdin=subprocess.PIPE)
    staged={}
    try:
        for j,case in enumerate(EXAMPLES):
            title,seed,begin,n,key,init=case
            rows=[next(r for r in records if r['tag']==k and r['seed']==seed) for k in TAGS]
            traces=[]
            for r in rows:
                with np.load(EV/'traces'/r['trace']) as z:t=dict(z)
                assert hashlib.sha256(b''.join(t[k].tobytes() for k in ('qpos','qvel','ctrl'))).hexdigest()==r['hash']
                t['x']=smooth(t['qpos'][:,0]);t['y']=smooth(t['qpos'][:,1],45)
                traces.append(t)
            h=human_record({'human':key});points=h['points']
            hx=smooth(points[:,0,0],24);hy=smooth(points[:,0,1],80)
            manifest=dict(section=title,seed=seed,first=f,frames=n,first_control_tick=begin,step=2,human=key,human_sha256=h['sha256'],human_tick=[],sources={r['tag']:r['hash'] for r in rows})
            shots.append(manifest);plate=decorate(case,j,rows,h)
            for i in ([min(47,n-1)] if test else range(n)):
                tick=begin+i*2;sample=init+round(i*120./25)
                manifest['human_tick'].append(sample)
                pic=plate.copy();d=ImageDraw.Draw(pic)
                v=traces[0]['cmd'][tick,0]
                label(d,(1007,39),f"cmd   {v:.3f} m/s    {tick*.02:05.2f} s",23,'#dee7eb',small=True)
                d.rectangle((32,74,32+round(1856*(i+1)/n),76),fill='#72d9c7')
                for k,x in enumerate(PANEL_X):
                    for side,az in enumerate([180.,90.]):
                        if k<4:
                            t=traces[k];frame=view(state,t['qpos'][tick],t['x'][tick],t['y'][tick],az)
                        else:
                            cache=key,sample,az
                            if cache not in staged:staged[cache]=view(state,None,hx[sample],hy[sample],az,points[sample])
                            frame=staged[cache]
                        pic.paste(frame,(x,PANEL_Y[side]))
                if test:pic.save(OUT/f'check_{j}.jpg',quality=94)
                else:
                    if f in [62,156,231,336]:pic.save(OUT/f'still_{f}.jpg',quality=95)
                    proc.stdin.write(pic.tobytes())
                f+=1
                if f%50==0 or test:print(f,'frames',round(time.perf_counter()-tic,1),flush=True)
    finally:
        state.close()
        if proc:proc.stdin.close();assert proc.wait()==0
    if test:return
    ffmpeg=ff.get_ffmpeg_exe()
    tiny=subprocess.check_output([ffmpeg,'-loglevel','error','-xerror','-threads','3','-i',str(name),'-vf','scale=48:27','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    assert len(tiny)==48*27*3*f and f==358
    doc=dict(fps=25,frames=f,time_s=f/25.,sha256=sha(name),size=name.stat().st_size,clips=shots)
    (OUT/'shots.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf8')
    print('checked',name,f,sha(name))
if __name__=='__main__':main('--preview' in sys.argv)
