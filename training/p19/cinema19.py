"""P1.9 simultaneous motion comparison. No dynamics integration or temporal interpolation."""
import argparse,hashlib,json,math,subprocess,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import imageio_ffmpeg as ff

from film_data import BASE,human_record,public_human,source_index,telemetry
from film_stage import Studio,DOT
from p17e import cinema as base
from p17e.cinema import (SIZE,DT,FPS,LEFT,RIGHT,TOP,W,H,TEXT,SOFT,DIM,FEET,RED,COL,
                          AMBER,RULE,font,text)
from p18 import cinema as old

PANEL='#151f34'
ORANGE='#ffd194'
SKY='#090e19'
Y=145

def clip_info(root,case,stage):
    tracks,cam,ticks,cmd=old.clip_info(root,case,stage)
    for row,t in zip(case['tracks'],tracks):
        t.update(telemetry(root/row['path'],row))
        with np.load(root/row['path'],allow_pickle=False) as z:
            if 'heeltoe' in z:t['heeltoe']=z['heeltoe']
    h=human_record(case)
    if h:
        if any(int(tag)>0 and a<=ticks[-1] and b>ticks[0] for a,b,tag in tracks[0]['s'].get('cues',[])):
            raise ValueError('Use a two-robot comparison for unpaired gesture sequences')
        if cam['upper']:raise ValueError('Use upper-body closeups only for the two-robot views')
        cam['xs']=(34,550,1066)
        cam['width']=500
        if cam['close']:cam['distance']=max(cam['distance'],1.75)
    else:
        cam['xs']=(LEFT,RIGHT)
        cam['width']=W
    cam['human']=h
    return tracks,cam,ticks,cmd

def show_metric(d,x,y,value,unit,c,decimals):
    num='—' if value is None or not np.isfinite(value) else f'{value:.{decimals}f}'
    text(d,x,y,num,25,c,'num')
    if num!='—':text(d,x+font(25,'num').getlength(num)+6,y+2,unit,15,SOFT,'num' if unit!='步/分' else 'normal')

def base_art(case,ts,cam,number,n,ticks,cmd):
    bg=Image.new('RGB',SIZE,SKY)
    d=ImageDraw.Draw(bg)
    h=cam['human']
    text(d,38,23,'A S T E R I A',19,COL[1],'mono')
    d.line((190,15,190,31),'#34465e',2)
    text(d,207,23,'UNITREE G1   /   P1.9',17,SOFT,'mono')
    text(d,441,22,'真人动捕与仿真对照' if h else '连续动作与仿真对照',16,DIM)
    text(d,1562,23,f"{number+1:02d}  /  {n:02d}",19,TEXT,'mono','rm')
    text(d,1420,23,f"SEED  {case['seed']}",17,DIM,'mono','rm')
    text(d,38,65,case['title'],34,TEXT,'strong',width=790)
    view='上身近景' if cam['upper'] else '足部近景' if cam['close'] else {'side':'侧视','oblique':'斜侧视','front':'正视'}[cam['view']]
    text(d,1562,65,view,18,SOFT,'normal','rm')
    text(d,1458,64,'0.5×' if case.get('slow') else '1.0×',21,COL[0] if case.get('slow') else COL[1],'num','rm')
    text(d,860,66,'G1 指令',16,DIM)
    width=cam['width']
    panels=([h] if h else [])+ts
    for j,(x,t) in enumerate(zip(cam['xs'],panels)):
        actor=t is h
        accent=ORANGE if actor else COL[j-int(bool(h))]
        label='真人动捕   /   CMU '+h['id'] if actor else t['row']['label']
        d.rounded_rectangle((x,98,x+width-1,762),11,PANEL)
        d.rounded_rectangle((x+15,110,x+20,133),2,accent)
        text(d,x+34,121,label,21,TEXT,'strong',width=width-195)
        fields=[('平均前速','speed_mps','m/s',2),('步频','cadence','步/分',0),('步长中位数','step_cm','cm',1)]
        for z,(name,key,unit,decimals) in enumerate(fields):
            xx=x+round(width*z/3)
            if z:d.line((xx,679,xx,720),'#334660',1)
            text(d,xx+16,678,name,15,DIM)
            show_metric(d,xx+16,706,t.get(key),unit,accent if z==2 else TEXT,decimals)
    text(d,LEFT,834,case['note'],20,TEXT,'normal',width=1524)
    if h:
        guide='真人与 G1 独立计时、按身高取景。真人步频与步长据双踝运动估算，G1 据落脚记录。绿点为 G1 质心，底条为双脚竖直力。'
    else:
        guide='两台 G1 使用相同指令。绿点标出全身质心，虚线连接地面投影。底条为左右脚竖直力。'
    if ts[0]['s'].get('pulses'):guide+='  红色为受推时段。'
    if any(t['fall'] for t in ts):guide+='  跌倒后保留末帧。'
    text(d,LEFT,872,guide,16,DIM,width=1523)
    return bg

def loadbar(d,x,width,load):
    if load is None:
        text(d,x+width/2,740,'初始帧，尚无接触力记录',15,DIM,'normal','mm')
        return
    left,right=[max(0.,float(v)) for v in load]
    total=left+right
    y=740
    text(d,x+15,y,f'左  {left:.0f} N',15,FEET[0],'normal',width=85)
    text(d,x+width-15,y,f'右  {right:.0f} N',15,FEET[1],'normal','rm',width=85)
    a,b=x+103,x+width-103
    d.rounded_rectangle((a,y-5,b,y+5),3,'#2d3b50')
    if total>.1:
        middle=a+round(left/total*(b-a))
        if middle>a:d.rectangle((a,y-5,middle-1,y+5),FEET[0])
        if middle<b:d.rectangle((middle,y-5,b,y+5),FEET[1])
        d.line(((a+b)/2,y-8,(a+b)/2,y+8),TEXT,1)

def paste(im,photo,x,width):
    off=(W-width)//2
    im.paste(photo if not off else photo.crop((off,0,off+width,H)),(x,Y))

def render(stage,bg,cam,ts,ticks,cmd,cache,k,hold=False):
    im=bg.copy()
    d=ImageDraw.Draw(im)
    v,w=cmd[k]
    text(d,1379,66,f'{v:.2f} m/s   {w:+.2f} rad/s',18,SOFT,'mono','rm')
    h=cam['human'];width=cam['width']
    if h:
        x=cam['xs'][0]
        i,cycle,status=source_index(h,k*DT)
        if hold:status='片段停留'
        if cache[2][0]!=i:cache[2]=(i,stage.human(h,i,cam))
        paste(im,cache[2][1],x,width)
        text(d,x+width-16,121,h['name']+'  ·  '+status,16,ORANGE,'strong','rm',width=157)
        text(d,x+16,740,'原片时刻',15,DIM)
        text(d,x+width-16,740,'%.3f / %.3f s     120 Hz'%((h['first']+i)/h['fps'],h['last']/h['fps']),16,ORANGE,'mono','rm')
    for j,t in enumerate(ts):
        x=cam['xs'][j+int(bool(h))]
        i=min(k,t['end'])
        msg,ink=base.status(t,i,i==t['end'])
        text(d,x+width-16,121,msg,17,ink,'strong','rm',width=152)
        if cache[j][0]!=i:cache[j]=(i,stage.robot(t,i,cam))
        paste(im,cache[j][1],x,width)
        if not h and not cam['upper'] and not cam['close'] and i in cam['insets']:
            base.stop_inset(im,x,t,i,j,cam)
        if cam['close'] and 'heeltoe' in t and t['s']['terrain']=='flat':
            for f,col in enumerate(FEET):
                px=x+15 if not f else x+width-15
                for z,value in enumerate(t['heeltoe'][i,f]):
                    name=('左','右')[f]+('脚跟','前掌')[z]
                    text(d,px,Y+22+z*23,f'{name}  {1000*value:.1f} mm',15,col,'normal','rm' if f else 'lm')
        loadbar(d,x,width,t['load'][i] if i else None)
    old.timebar(d,ts,cam,ticks,k,hold)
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
    dest=out/'G1_P19.mp4'
    cmd=[ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x900','-r',str(FPS),
         '-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast','-crf','16','-threads','4',
         '-movflags','+faststart',str(dest)]
    start=time.perf_counter()
    count=0
    chapters=[]
    stage=Studio()
    pipe=None
    try:
        if not args.stills:pipe=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        for j,case in enumerate(scenes):
            tracks,cam,ticks,control=clip_info(path.parent,case,stage)
            background=base_art(case,tracks,cam,j,len(scenes),ticks,control)
            cache=[(-1,None)]*3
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
            human=cam['human']
            if human:
                chapter['human']=public_human(human)
                chapter['human']['samples']=[source_index(human,k*DT)[0]+human['first'] for k in ticks]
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
