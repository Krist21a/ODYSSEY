"""Synchronized 25 fps film of two real 50 Hz MuJoCo logs. No interpolation or new dynamics."""
import argparse
import json
import hashlib
import math
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import time

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from cinema_stage import HERE,W,H,Stage,prepare,lens

SIZE=(1600,900)
FPS=25
DT=.02
BASE=HERE/'run/eval'
BACKGROUND='#090e19'
SURFACE='#141e30'
RULE='#26384c'
TEXT='#f2f6ff'
DIM='#a1b4cb'
SOFT='#cdd9ed'
COL=('#c4aeff','#77e9dc')
FEET=('#6ed3ff','#ffc589')
AMBER='#ffd78e'
RED='#ff996f'
FONTS=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
LEFT=38
RIGHT=812
TOP=151

@lru_cache(maxsize=64)
def font(size,style):
    name={'strong':'msyhbd.ttc','normal':'msyh.ttc','mono':'consolab.ttf',
          'num':'seguisb.ttf','small':'segoeui.ttf'}[style]
    return ImageFont.truetype(str(FONTS/name),size)

def text(d,x,y,s,px=18,col=TEXT,style='normal',anchor='lm',width=None):
    s=str(s)
    f=font(px,style)
    if width is not None:
        while f.getlength(s)>width and px>14:
            px-=1
            f=font(px,style)
        if f.getlength(s)>width:
            raise ValueError('Caption too long for one line: '+s)
    d.text((x,y),s,font=f,fill=col,anchor=anchor)

def read_track(root,row):
    src=root/row['path']
    with np.load(src,allow_pickle=False) as z:
        t={k:z[k] for k in ('qpos','time','cmd','push','contact','feet','track','reference')}
        t['s']=json.loads(str(z['scenario']))
        t['fall']=bool(z['terminated'])
    n=len(t['time'])
    if t['qpos'].shape!=(n,36) or not np.allclose(t['time'],np.arange(n)*DT):
        raise ValueError('Expected 50 Hz G1 qpos in '+str(src))
    if len(t['reference'])!=t['s']['n']+1:
        raise ValueError('Incomplete planned trajectory in '+str(src))
    if not np.isfinite(t['qpos']).all() or not np.isfinite(t['reference']).all():
        raise ValueError('Non-finite replay state in '+str(src))
    t['end']=n-1
    t['row']=row
    t['digest']=hashlib.sha256(src.read_bytes()).hexdigest()
    prepare(t)
    return t

def clip_info(root,case):
    if len(case['tracks'])!=2:raise ValueError('Supply exactly two tracks')
    ts=[read_track(root,row) for row in case['tracks']]
    a,b=ts
    n=min(a['end'],b['end'])+1
    if not (np.allclose(a['reference'],b['reference']) and np.allclose(a['cmd'][:n],b['cmd'][:n])
            and np.allclose(a['push'][:n],b['push'][:n]) and np.allclose(a['qpos'][0],b['qpos'][0])
            and all(t['s']['seed']==case['seed'] for t in ts)):
        raise ValueError('Replay pair must share the start, command and perturbation')
    end=max(t['end'] for t in ts)
    first=max(0,round(case.get('start_s',0.)/DT))
    last=min(end,round(case.get('end_s',end*DT)/DT))
    if first>=last:raise ValueError('Empty replay interval')
    slow=bool(case.get('slow',False))
    ticks=list(range(first,last+1,1 if slow else 2))
    if ticks[-1]!=last:ticks.append(last)
    settings=lens(case,ts)
    cmd=max(ts,key=lambda t:t['end'])['cmd']
    # Use one physical scale for each stop in both panels. Inset data are XY pelvis
    # positions relative to the command at rest. Never recenter on the measured stop.
    moving=np.linalg.norm(cmd,axis=1)>.0001
    settings['insets']={}
    screen_axis=np.array([math.sin(math.radians(settings['azimuth'])),-math.cos(math.radians(settings['azimuth']))])
    for left,right in segments(~moving):
        if not left or right-left<10:continue
        target=a['reference'][left,:2]
        limits=[np.linalg.norm(t['qpos'][left:right,:2]-target,axis=1).max()
                for t in ts if t['end']>=left]
        radius=max([.115]+limits)*1.1
        side=[t['end']>=left and np.mean((t['qpos'][left:right,:2]-target-settings['shift'])@screen_axis)>.26 for t in ts]
        for i in range(left,right):
            settings['insets'][i]=(left,target,radius,side)
    return ts,settings,ticks,cmd

def segments(values):
    flags=np.r_[False,values,False]
    return np.flatnonzero(flags[1:]!=flags[:-1]).reshape(-1,2)

def base_art(case,ts,settings,number,n,ticks,cmd):
    bg=Image.new('RGB',SIZE,BACKGROUND)
    d=ImageDraw.Draw(bg)
    start,end=ticks[0],ticks[-1]
    s=ts[0]['s']
    text(d,LEFT,24,'A S T E R I A',19,COL[1],'mono')
    d.line((193,16,193,32),RULE,2)
    text(d,214,24,'UNITREE G1',17,SOFT,'mono')
    d.line((337,16,337,32),RULE,2)
    text(d,356,23,'步态与停车',16,DIM)
    text(d,1562,24,f"{number+1:02d}  /  {n:02d}",19,TEXT,'mono','rm')
    text(d,1410,24,f"SEED  {case['seed']}",17,DIM,'mono','rm')
    title=case['title']
    text(d,LEFT,67,title,35,TEXT,'strong',width=820)
    view='足部近景' if settings['close'] else {'side':'侧视','oblique':'斜侧视','front':'正视','feet':'足部近景'}[settings['view']]
    text(d,978,66,view,18,DIM,'normal','rm')
    x=1010
    d.rounded_rectangle((x,49,x+80,85),7,'#21263d' if case.get('slow') else '#123039')
    text(d,x+40,66,'0.5×' if case.get('slow') else '1.0×',20,COL[0] if case.get('slow') else COL[1],'num','mm')
    text(d,1124,66,'速度指令',17,DIM)
    text(d,1295,67,'m/s',18,DIM,'num')
    text(d,1372,66,'转向',17,DIM)
    text(d,1503,67,'rad/s',18,DIM,'num')
    for j,(x,t) in enumerate(zip((LEFT,RIGHT),ts)):
        row=t['row']
        d.rounded_rectangle((x,102,x+W-1,760),12,SURFACE)
        d.rounded_rectangle((x+17,115,x+22,137),2,COL[j])
        text(d,x+36,125,row['label'],23,TEXT,'strong',width=445)
        text(d,x+18,692,'行进步频',16,DIM)
        cadence=row.get('cadence')
        rate='—' if cadence is None or not np.isfinite(cadence) else f'{cadence:.0f}'
        text(d,x+18,728,rate,31,COL[j],'num')
        text(d,x+84,731,'步/分',16,SOFT)
        d.line((x+148,692,x+148,739),RULE,1)
        d.line((x+315,692,x+315,739),RULE,1)
        for side in (0,1):
            y=701+side*29
            text(d,x+337,y,('左足','右足')[side],16,DIM)
            x1,x2=x+405,x+W-22
            d.rounded_rectangle((x1,y-5,x2,y+5),3,'#26374b')
            mask=t['contact'][start:end+1,side].astype(bool)
            scale=(x2-x1)/(end-start+1)
            for a,b in segments(mask):
                p,q=x1+round(a*scale),x1+round(b*scale)
                d.rectangle((p,y-5,max(p,q-1),y+5),('#4c8dab','#b1875d')[side])
            if t['end']<end:
                d.rectangle((x1+max(0,round((t['end']-start+1)*scale)),y-5,x2,y+5),'#101725')
    x0,x1=LEFT,1340
    time_x=lambda k:x0+round((x1-x0)*max(0,min(1,(k-start)/(end-start))))
    d.rounded_rectangle((x0,792,x1,797),3,RULE)
    stop=[]
    moving=np.linalg.norm(cmd,axis=1)>.0001
    for a,b in segments(moving):
        if a>end or b<=start:continue
        left,right=time_x(a),time_x(b)
        if right>left:d.rectangle((left,792,right,797),'#41566b')
        if start<=b<=end:stop.append(time_x(b))
    for xx in stop:
        d.line((xx,784,xx,805),AMBER,2)
    text(d,LEFT,830,case['note'],20,TEXT,'normal',width=1523)
    legend='白点为指令路径，黄圈半径 5 cm。蓝点和橙点记录左右脚触地，色条显示触地时段。'
    if any(k in settings['insets'] for k in ticks):legend+='  停车小图显示骨盆轨迹。'
    if s.get('pulses'):legend+='  红色标记为受推时段。'
    if any(t['fall'] for t in ts):legend+='  跌倒后保留终止帧。'
    text(d,LEFT,871,legend,16,DIM,width=1523)
    return bg

def status(t,i,terminal):
    row=t['row']
    if terminal:
        return row['result'],COL[1] if row['pass'] else RED
    norm=math.hypot(*t['push'][i])
    if norm>.01:return f'受推   {norm:.0f} N',RED
    if i<t['s']['a']:return '准备',SOFT
    v,w=t['cmd'][i]
    if abs(v)+abs(w)<.0001:return '停车指令',AMBER
    if abs(w)>.01:return ('左转' if w>0 else '右转'),SOFT
    return '直行',SOFT

def stop_inset(im,x,t,i,j,settings):
    """Top down with the commanded heading to the right. Radius stays fixed at 5 cm."""
    start,target,radius,side=settings['insets'][i]
    heading=t['reference'][start,2]
    c,s=math.cos(heading),math.sin(heading)
    points=t['qpos'][start:i+1,:2]-target
    coords=points@np.array([[c,s],[s,-c]])
    scale=63/radius
    size=160
    u=3
    overlay=Image.new('RGBA',(size*u,184*u))
    canvas=ImageDraw.Draw(overlay)
    canvas.rounded_rectangle((0,0,size*u-1,184*u-1),10*u,(10,19,33,224),outline='#405370',width=2)
    cx,cy=size*.5*u,103*u
    extent=69*u
    for a,b,c1,d1 in ((cx-extent,cy,cx+extent,cy),(cx,cy-extent,cx,cy+extent)):
        canvas.line((a,b,c1,d1),fill='#364762',width=3)
    rr=.05*u*scale
    canvas.ellipse((cx-rr,cy-rr,cx+rr,cy+rr),fill=(74,64,49,255),outline=AMBER,width=4)
    canvas.line((cx-10,cy,cx+10,cy),fill=AMBER,width=4)
    canvas.line((cx,cy-10,cx,cy+10),fill=AMBER,width=4)
    screen=coords*(scale*u)+(cx,cy)
    if len(screen)>1:
        canvas.line([tuple(p) for p in screen],fill=COL[j],width=5,joint='curve')
    fx,fy=screen[-1]
    canvas.ellipse((fx-13,fy-13,fx+13,fy+13),fill=COL[j],outline=TEXT,width=3)
    text(canvas,12*u,17*u,'停车俯视',15*u,SOFT,'normal')
    text(canvas,147*u,16*u,'5 cm',15*u,AMBER,'num','rm')
    overlay=overlay.resize((size,184),Image.Resampling.LANCZOS)
    dx=x+W-size-17
    if side[j]:dx=x+17
    im.paste(overlay,(dx,TOP+16),overlay)

def render(stage,bg,settings,ts,ticks,cmd,cache,k,hold=False):
    im=bg.copy()
    d=ImageDraw.Draw(im)
    start,end=ticks[0],ticks[-1]
    v,w=cmd[k]
    text(d,1284,66,f'{v:.2f}',23,TEXT,'mono','rm')
    text(d,1493,66,f'{w:+.2f}',23,TEXT,'mono','rm')
    for j,(x,t) in enumerate(zip((LEFT,RIGHT),ts)):
        i=min(k,t['end'])
        terminal=i==t['end']
        msg,ink=status(t,i,terminal)
        text(d,x+W-18,125,msg,18,ink,'strong','rm',width=250)
        if cache[j][0]!=i:
            cache[j]=(i,stage.view(t,i,settings))
        im.paste(cache[j][1],(x,TOP))
        if i in settings['insets']:stop_inset(im,x,t,i,j,settings)
        err=100*np.linalg.norm(t['qpos'][i,:2]-t['reference'][i,:2])
        stopped=not t['fall'] and terminal
        label='终点偏差' if stopped else '位置偏差'
        if terminal and t['fall']:label='跌倒时偏差'
        if stopped and t['row'].get('error_cm') is not None:
            err=t['row']['error_cm']
        text(d,x+171,692,label,16,DIM)
        err_px=27 if err>=100 else 31
        text(d,x+171,728,f'{err:.1f}',err_px,TEXT,'num')
        text(d,x+171+font(err_px,'num').getlength(f'{err:.1f}')+8,731,'cm',18,SOFT,'num')
        x1,x2=x+405,x+W-22
        xx=x1+round((x2-x1)*max(0,i-start)/(end-start))
        for side in (0,1):
            y=701+side*29
            active=t['contact'][i,side]
            d.ellipse((x+381,y-5,x+391,y+5),fill=FEET[side] if active else None,outline=FEET[side])
        d.line((xx,687,xx,744),TEXT,2)
    x=LEFT+round((1340-LEFT)*(k-start)/(end-start))
    if k>start:d.rectangle((LEFT,792,x,797),COL[1])
    for a,_,_ in ts[0]['s'].get('pulses',[]):
        if a>end or a+5<start:continue
        scale=(1340-LEFT)/(end-start)
        d.rounded_rectangle((LEFT+round((max(a,start)-start)*scale),788,
                             LEFT+round((min(a+5,end)-start)*scale),801),3,RED)
    d.ellipse((x-5,789,x+5,799),TEXT)
    if hold:
        caption='末帧停留' if all(k>=t['end'] for t in ts) else '片段停留'
        text(d,1562,794,caption,18,SOFT,'normal','rm')
    else:
        text(d,1562,795,f'{k*DT:.2f} / {end*DT:.2f} s',20,SOFT,'mono','rm')
    return im

def frame_choice(case,ticks,tracks):
    if 'snapshot_s' in case:return min(ticks,key=lambda i:abs(i*DT-case['snapshot_s']))
    falls=[t['end'] for t in tracks if t['fall']]
    if falls and ticks[0]<min(falls)<ticks[-1]:return next(k for k in ticks if k>=min(falls))
    a,b=ticks[0],ticks[-1]
    s=tracks[0]['s']
    for at,_,_ in s.get('pulses',[]):
        if a<at and at+5<=b:return min(ticks,key=lambda k:abs(k-at-3))
    # Prefer a clearly visible swing near mid-sequence; no poses are edited for the still.
    mid=a+.52*(b-a)
    def merit(k):
        t=tracks[1]
        feet=t['feet'][min(k,t['end'])]
        return np.linalg.norm(feet[0,:2]-feet[1,:2]) + .9*abs(feet[0,2]-feet[1,2])-.41*abs(mid-k)/(b-a)
    return max(ticks,key=merit)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path,nargs='?',default=BASE/'movie.json')
    p.add_argument('--output',type=Path)
    p.add_argument('--stills',action='store_true',help='Render only the stills, with no MP4.')
    p.add_argument('--hold',type=float,default=1.,help='Pause at each final image for this many seconds.')
    args=p.parse_args()
    path=args.manifest.resolve()
    out=args.output.resolve() if args.output else path.parent
    out.mkdir(parents=True,exist_ok=True)
    scenes=json.loads(path.read_text(encoding='utf-8-sig'))['cases']
    if not scenes:raise ValueError('No replay cases')
    dest=out/'G1_P17E.mp4'
    cmd=[ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x900','-r',str(FPS),
         '-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast','-crf','16','-threads','4',
         '-movflags','+faststart',str(dest)]
    start=time.perf_counter()
    count=0
    chapters=[]
    stage=Stage()
    pipe=None
    try:
        if not args.stills:pipe=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        for j,case in enumerate(scenes):
            tracks,cam,ticks,control=clip_info(path.parent,case)
            base=base_art(case,tracks,cam,j,len(scenes),ticks,control)
            cache=[(-1,None),(-1,None)]
            key=frame_choice(case,ticks,tracks)
            hold=max(0,round(FPS*case.get('hold_s',args.hold)))
            mark=count
            for k in ([key] if args.stills else ticks):
                img=render(stage,base,cam,tracks,ticks,control,cache,k)
                if k==key:img.save(out/f'frame_{j+1}.png')
                if k==ticks[-1] and k in cam['insets']:img.save(out/f'stop_{j+1}.png')
                if pipe:
                    pipe.stdin.write(img.tobytes())
                    count+=1
            if pipe and hold:
                still=render(stage,base,cam,tracks,ticks,control,cache,ticks[-1],True).tobytes()
                for i in range(hold):
                    pipe.stdin.write(still)
                    count+=1
            chapter=dict(title=case['title'],seed=case['seed'],from_s=mark/FPS,to_s=count/FPS,
                         speed=.5 if case.get('slow') else 1.,frames=ticks,hold=hold,
                         view=cam['view'],close=cam['close'],still_tick=key,
                         tracks=[dict(path=t['row']['path'],sha256=t['digest'],last_frame=t['end']) for t in tracks])
            chapters.append(chapter)
            print('Part',j+1,case['seed'],'frames',count,'elapsed',round(time.perf_counter()-start,1),'s',flush=True)
    finally:
        stage.close()
        if pipe:
            pipe.stdin.close()
            if pipe.wait()!=0:raise RuntimeError('Encoder stopped')
    if args.stills:return
    stream=ff.read_frames(str(dest))
    info=next(stream)
    decoded=sum(1 for _ in stream)
    if tuple(info['size'])!=SIZE or info['fps']!=FPS or decoded!=count:
        raise RuntimeError(f'Film validation failed ({info}, frame count {decoded} vs {count})')
    result=dict(frames=count,decoded=decoded,duration_s=count/FPS,fps=FPS,size=SIZE,
                sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),chapters=chapters)
    (out/'video.json').write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
    print('Decoded',decoded,'frames,',count/FPS,'seconds,',dest.stat().st_size,'bytes',flush=True)

if __name__=='__main__':main()
