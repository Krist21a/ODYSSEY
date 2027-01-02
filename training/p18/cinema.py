"""Draw P1.8 paired G1 state logs with cue timing and a separate retargeting reference."""
from pathlib import Path
import argparse,hashlib,json,math,subprocess,time
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image,ImageDraw
from cinema_signals import HERE,memory,BONES
from p17e import cinema as base
from p17e.cinema import (Stage, SIZE, DT, FPS, LEFT, RIGHT, TOP, W, H,
                          TEXT, SOFT, DIM, FEET, RED, COL, AMBER, RULE, font, text)
BASE=HERE/'run/eval'
SKY='#0a0f1b'
PANEL='#151f34'
EDGE='#32445f'

def clip_info(root,case,stage):
    view=case.get('view','oblique')
    upper=case.get('upper',False) or view=='upper'
    layout=dict(case,view='oblique' if view=='upper' else view,close=case.get('close',False) and not upper)
    tracks,cam,ticks,cmd=base.clip_info(root,layout)
    phases,angles,target=memory(root,case,stage.model,stage.d)
    cam.update(phases=phases,angles=angles,upper=upper,
               show_target=case.get('show_target',not upper and not cam['close']))
    if upper:
        cam.update(elevation=-6.,z=.953,distance=2.07)
    # Keep one shared orientation and scale over the whole clip, including both arms.
    a=math.radians(cam['azimuth'])
    b=math.radians(-cam['elevation'])
    projection=np.array([[math.sin(a),-math.cos(a),0.],
                         [math.cos(a)*math.sin(b),math.sin(a)*math.sin(b),math.cos(b)]])
    joints=(target-target[:,:1])@projection.T
    joints[:,:,1]*=-1
    used=joints[min(len(joints)-1,ticks[0]):ticks[-1]+1]
    bot=used.min(axis=(0,1))
    top=used.max(axis=(0,1))
    scale=float(np.min(np.array([151.,204.])/np.maximum(.001,top-bot)))
    cam['joint_xy']=(joints-.5*(top+bot))*scale
    cam['amplitude']=max(20.,max(float(abs(a[:,1:]).max()) for a in angles))
    return tracks,cam,ticks,cmd

def target_panel(im,cam,k):
    """FK of the right policy's retargeted joint angles on its measured base."""
    scale=3
    w,h=186,304
    panel=Image.new('RGBA',(w*scale,h*scale))
    d=ImageDraw.Draw(panel)
    d.rounded_rectangle((0,0,w*scale-1,h*scale-1),radius=12*scale,fill=(12,20,37,245),outline='#475a79',width=3)
    text(d,93*scale,22*scale,'重定向目标',17*scale,TEXT,'strong','mm')
    text(d,93*scale,281*scale,'对齐右侧骨盆',14*scale,DIM,'normal','mm')
    pts=(cam['joint_xy'][min(k,len(cam['joint_xy'])-1)]+[93,151])*scale
    for j in range(1,4):
        y=(36+57*j)*scale
        d.line((13*scale,y,173*scale,y),'#1b2b41',2)
    for a,b in BONES:
        color=SOFT if (a,b) in [(0,1),(1,2),(3,7),(11,15)] else FEET[0 if b in (3,4,5,6,11,12,13,14) else 1]
        d.line([tuple(pts[a]),tuple(pts[b])],color,width=scale*(5 if b==1 else 3))
    for j,(x,y) in enumerate(pts):
        r=(10 if j==2 else 4 if j<3 else 3)*scale
        d.ellipse((x-r,y-r,x+r,y+r),fill=TEXT,outline='#24334a',width=2)
    panel=panel.resize((w,h),Image.Resampling.LANCZOS)
    im.paste(panel,(800-w//2,256),panel)

def chart(d,x,angles,cam,ticks):
    start,end=ticks[0],ticks[-1]
    x0=x+437
    d.rounded_rectangle((x0-7,682,x+W-15,749),5,fill='#101a2b')
    d.line((x0,716,x+W-20,716),EDGE)
    for j in (1,2):
        path=[(x0+(k-start)/(end-start)*293,716-27*angles[k,j]/cam['amplitude'])
              for k in range(start,min(len(angles),end+1))]
        if len(path)>1:d.line(path,FEET[j-1],width=2,joint='curve')

def base_art(case,ts,cam,number,n,ticks,cmd):
    bg=Image.new('RGB',SIZE,SKY)
    d=ImageDraw.Draw(bg)
    text(d,38,25,'A S T E R I A',19,COL[1],'mono')
    d.line((190,17,190,33),EDGE,2)
    text(d,207,25,'UNITREE G1   /   P1.8',17,SOFT,'mono')
    text(d,441,24,'全身协调与动作衔接',16,DIM)
    text(d,1562,24,f"{number+1:02d}  /  {n:02d}",19,TEXT,'mono','rm')
    text(d,1420,24,f"SEED  {case['seed']}",17,DIM,'mono','rm')
    text(d,38,67,case['title'],35,TEXT,'strong',width=790)
    view='上身近景' if cam['upper'] else '足部近景' if cam['close'] else {'side':'侧视','oblique':'斜侧视','front':'正视'}[cam['view']]
    text(d,1562,67,view,18,SOFT,'normal','rm')
    text(d,1458,66,'0.5×' if case.get('slow') else '1.0×',21,COL[0] if case.get('slow') else COL[1],'num','rm')
    text(d,883,67,'动作指令',16,DIM)
    for j,(x,t) in enumerate(zip((LEFT,RIGHT),ts)):
        row=t['row']
        d.rounded_rectangle((x,102,x+W-1,760),12,PANEL)
        d.rounded_rectangle((x+17,115,x+22,137),2,COL[j])
        text(d,x+36,125,row['label'],23,TEXT,'strong',width=453)
        for offset in (149,289,421):
            d.line((x+offset,692,x+offset,740),EDGE,1)
        pose=row.get('pose_deg')
        text(d,x+17,692,'腰臂 RMSE',15,DIM)
        value='—' if pose is None else f'{pose:.1f}°'
        text(d,x+17,728,value,30,COL[j],'num')
        text(d,x+306,692,'腰部转角',15,DIM)
        chart(d,x,cam['angles'][j],cam,ticks)
    text(d,LEFT,834,case['note'],20,TEXT,'normal',width=1524)
    guide='腰臂 RMSE 为动作指令期间 17 个关节的角度均方根误差。肩关节俯仰曲线为左蓝、右橙。'
    if cam['show_target']:guide+='  中间为 P1.8 的重定向目标。'
    if ts[0]['s'].get('pulses'):guide+='  红色为受推时段。'
    if any(t['fall'] for t in ts):guide+='  跌倒后保留终止帧。'
    text(d,LEFT,872,guide,16,DIM,width=1524)
    return bg

def timebar(d,ts,cam,ticks,k,hold):
    start,end=ticks[0],ticks[-1]
    x0,x1=LEFT,1341
    scale=(x1-x0)/(end-start+1)
    xx=lambda q:round(x0+(q-start)*scale)
    for a,b,label in cam['phases']:
        if b<=start or a>end:continue
        active=a<=k<b
        if active:text(d,967,66,label,23,COL[1],'strong',width=170)
        left=xx(max(a,start));right=xx(min(b,end+1))-2
        if right-left<2:continue
        d.rounded_rectangle((left,776,right,810),radius=min(5,(right-left)//2),fill='#1a494c' if active else '#202e43')
        if right-left>=font(16,'strong').getlength(label)+8:
            text(d,(left+right)/2,792,label,16,COL[1] if active else SOFT,'strong','mm')
    d.line((x0,812,xx(k),812),COL[1],3)
    d.line((xx(k),774,xx(k),814),TEXT,2)
    for a,_,_ in ts[0]['s'].get('pulses',[]):
        if a>end or a+5<start:continue
        d.rectangle((xx(max(a,start)),810,xx(min(end,a+5)),814),RED)
    if hold:
        caption='末帧停留' if all(k>=t['end'] for t in ts) else '片段停留'
        text(d,1562,793,caption,18,SOFT,'normal','rm')
    else:text(d,1562,793,f'{k*DT:.2f} / {end*DT:.2f} s',20,SOFT,'mono','rm')

def render(stage,bg,cam,ts,ticks,cmd,cache,k,hold=False):
    im=bg.copy()
    d=ImageDraw.Draw(im)
    v,w=cmd[k]
    text(d,1379,67,f'{v:.2f} m/s   {w:+.2f} rad/s',18,SOFT,'mono','rm')
    for j,(x,t) in enumerate(zip((LEFT,RIGHT),ts)):
        i=min(k,t['end'])
        terminal=i==t['end']
        msg,ink=base.status(t,i,terminal)
        text(d,x+W-18,125,msg,18,ink,'strong','rm',width=250)
        if cache[j][0]!=i:cache[j]=(i,stage.view(t,i,cam))
        im.paste(cache[j][1],(x,TOP))
        err=100*np.linalg.norm(t['qpos'][i,:2]-t['reference'][i,:2])
        label='跌倒时偏差' if terminal and t['fall'] else '终点偏差' if terminal else '位置偏差'
        text(d,x+165,692,label,15,DIM)
        value=f'{err:.1f}'
        text(d,x+165,728,value,26,TEXT,'num')
        text(d,x+171+font(26,'num').getlength(value),730,'cm',16,SOFT,'num')
        yaw=cam['angles'][j][i,0]
        text(d,x+305,728,f'{yaw:+.1f}°',26,TEXT,'num')
        xx=x+437+293*max(0,i-ticks[0])/(ticks[-1]-ticks[0])
        d.line((xx,685,xx,746),TEXT,2)
    if cam['show_target']:target_panel(im,cam,k)
    timebar(d,ts,cam,ticks,k,hold)
    return im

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
    dest=out/'G1_P18.mp4'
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
            tracks,cam,ticks,control=clip_info(path.parent,case,stage)
            background=base_art(case,tracks,cam,j,len(scenes),ticks,control)
            cache=[(-1,None),(-1,None)]
            key=base.frame_choice(case,ticks,tracks)
            hold=max(0,round(FPS*case.get('hold_s',args.hold)))
            mark=count
            for k in ([key] if args.stills else ticks):
                img=render(stage,background,cam,tracks,ticks,control,cache,k)
                if k==key:img.save(out/f'frame_{j+1}.png')
                if k==ticks[-1] and k in cam['insets']:img.save(out/f'stop_{j+1}.png')
                if pipe:
                    pipe.stdin.write(img.tobytes())
                    count+=1
            if pipe and hold:
                still=render(stage,background,cam,tracks,ticks,control,cache,ticks[-1],True).tobytes()
                for i in range(hold):
                    pipe.stdin.write(still)
                    count+=1
            chapter=dict(title=case['title'],seed=case['seed'],from_s=mark/FPS,to_s=count/FPS,
                         speed=.5 if case.get('slow') else 1.,frames=ticks,hold=hold,
                         view=cam['view'],close=cam['close'],upper=cam['upper'],phases=cam['phases'],still_tick=key,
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
