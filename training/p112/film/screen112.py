"""Compose the three-controller replay and its independent CMU reference."""
import math
import numpy as np
from PIL import Image,ImageDraw

from records112 import base, source_index, DT
from p17e.cinema import (SIZE,FPS,W,H,TEXT,SOFT,DIM,FEET,RED,AMBER,RULE,font,text)
from cinema19 import show_metric, loadbar, paste

SKY='#090e19'
PANEL='#151f34'
ORANGE='#ffd194'
VIOLET='#c4aeff'
MINT='#77e9dc'
PINK='#ff956d'
BLUE='#96c9ff'
ACCENT=(VIOLET,BLUE,MINT)

def spanx(x,ticks,k):
    f=(k-ticks[0])/(ticks[-1]-ticks[0]+1)
    return x+271+round(np.clip(f,0.,1.)*211)

def footprints(d,x,ticks,t,cam):
    # Ground contacts read from MuJoCo at 50 Hz. A coloured block is contact, not a new step.
    a,b=ticks[0],ticks[-1]
    xx=lambda i:spanx(x,ticks,i)
    for side in (0,1):
        y=687+side*26
        text(d,x+215,y,('左足','右足')[side],15,FEET[side])
        d.rounded_rectangle((xx(a),y-5,xx(b+1),y+5),3,'#2a3951')
        for i,j in base.segments(t['contact'][a:b+1,side]):
            p,q=xx(i+a),xx(j+a)
            d.rectangle((p,y-5,max(p,q-1),y+5),('#4e9ac9','#c8925b')[side])
        if t['end']<b:
            stop=xx(t['end']+1)
            d.rectangle((stop,y-6,xx(b+1),y+6),'#0e1829')
    for i,j in cam['pulses']:
        if i>b or j<=a:continue
        p=xx(i-1);q=max(p+2,xx(j-1))
        d.rectangle((p,673,q,677),PINK)
        d.line((p,678,p,720),'#fd9a77',1)
    hit=t['pair'].get('step_t')
    if hit is not None and a<=hit<=b:
        px=xx(hit)
        y=687 if t['pair']['step_foot']=='left' else 713
        d.ellipse((px-5,y-5,px+5,y+5),fill=MINT,outline='#183c4b',width=1)

def art(case,ts,cam,number,n,ticks,preview):
    bg=Image.new('RGB',SIZE,SKY)
    d=ImageDraw.Draw(bg)
    h=cam['human']
    text(d,35,23,'A S T E R I A',19,MINT,'mono')
    d.line((188,15,188,31),'#34465e',2)
    text(d,205,23,'UNITREE G1   /   P1.12',17,SOFT,'mono')
    label='附加测距与抬膝补偿' if cam.get('range') else '全身角动量、手势预判与地形'
    text(d,442,22,label if not preview else '测试预览   /   全部为旧版数据',16,DIM if not preview else RED)
    kind=f"坡度  {cam['slope']:+g}°" if cam['slope'] else {'flat':'平地','shards':'碎块  11–21 mm','riser':'台阶  32 mm'}.get(cam['terrain'],cam['terrain'])
    text(d,740,22,kind,16,ORANGE if cam['slope'] or cam['terrain']!='flat' else SOFT,'strong')
    if cam.get('range'):text(d,940,22,'仅右栏  /  24 条仿真测距射线',16,MINT,'strong')
    elif cam.get('anticipate'):text(d,940,22,'P1.12  手势预告  0.24 s',16,MINT,'strong')
    text(d,1566,23,f"{number+1:02d}  /  {n:02d}",19,TEXT,'mono','rm')
    text(d,1418,23,f"SEED  {case['seed']}",17,DIM,'mono','rm')
    text(d,35,65,case['title'],34,TEXT,'strong',width=752)
    view='上身近景' if cam['upper'] else '足部近景' if cam['close'] else {'side':'侧视','oblique':'斜侧视','front':'正视'}[cam['view']]
    text(d,1566,65,view,18,SOFT,'normal','rm')
    text(d,1460,64,'0.5×' if case.get('slow') else '1.0×',21,VIOLET if case.get('slow') else MINT,'num','rm')
    text(d,1010,66,'指令',16,DIM)
    width=cam['width']
    panels=([h] if h else [])+ts
    for j,(x,t) in enumerate(zip(cam['xs'],panels)):
        actor=t is h
        accent=ORANGE if actor else ACCENT[j-int(bool(h))]
        label='真人动捕   /   CMU '+h['id'] if actor else t['row']['label']
        d.rounded_rectangle((x,98,x+width-1,762),11,PANEL)
        d.rounded_rectangle((x+14,110,x+19,133),2,accent)
        text(d,x+31,121,label,20,TEXT,'strong',width=width-142)
        if h:
            if h.get('stumble'):
                fields=['胸盆轴倾角','骨盆平速','动捕频率'] if actor else ['机身倾角','骨盆平速','位置偏差']
                for z,name in enumerate(fields):
                    xx=x+round(width*z/3)
                    if z:d.line((xx,679,xx,720),'#334660',1)
                    text(d,xx+13,678,name,15,DIM)
                continue
            data=h if actor else t['row']
            fields=[('平均前速','speed_mps','m/s',2),('步频','cadence','步/分',0),('步长中位数','step_cm','cm',1)]
            for z,(name,key,unit,decimals) in enumerate(fields):
                xx=x+round(width*z/3)
                if z:d.line((xx,679,xx,720),'#334660',1)
                text(d,xx+13,678,name,15,DIM)
                show_metric(d,xx+13,706,data.get(key),unit,accent if z==2 else TEXT,decimals)
        else:
            for xx in (x+99,x+202):d.line((xx,679,xx,720),'#334660',1)
            text(d,x+14,683,'机身倾角',15,DIM)
            text(d,x+112,683,{'arm':'腰臂误差','momentum':'腰臂误差' if cam['cues'] else '位置偏差','step':'落点偏移'}.get(cam['counter'],'位置偏差'),15,DIM)
            footprints(d,x,ticks,t,cam)
    text(d,34,837,case['note'],20,TEXT,'normal',width=1532)
    if h and h.get('stumble'):
        guide='CMU 104_13 独立计时，未记录匹配推力。真人角度取胸与骨盆连线，G1 取骨盆坐标轴。受推倒计时与指令只对应右侧三台 G1。'
    elif h:
        guide='真人与 G1 各按原始计时、身高独立取景。真人步频与步长据双踝运动估算，G1 据落脚记录。绿点为 G1 全身质心，底条为双脚竖直力。'
    else:
        guide='三版共用初态、外力。' if cam['anticipate'] else '三版共用初态、指令和外力。'
        if not cam['upper']:guide+='绿点为质心。'
        guide+='蓝、橙条记录左右脚触地，底条为竖直力。'
        if cam['pulses']:guide+='红线标记受推。'
        if any(t['fall'] for t in ts):guide+='跌倒后保留终止帧。'
        if cam['counter']=='momentum':
            guide+='曲线为绕全身质心的角动量模长，三栏同尺度。'
            if cam['cues']:guide+='腰臂误差对照手势目标。'
        elif cam['counter']=='arm':guide+='腰臂误差仅在手势指令期间显示。'
        elif cam['counter']=='step':guide+='落点偏移为相对同版无推对照沿外力方向的变化。'
        if cam['close']:guide+='净空相对局部地面，负值含仿真压入。'
    if cam.get('range'):
        guide='右栏额外使用仿真测距与腿部补偿。蓝、橙条记录双脚接触，底条为竖直力。'
        if cam['close']:guide+='净空相对足下局部地面，负值含仿真压入。'
        if cam['anticipate']:guide+='中、右栏有手势预告。'
        if any(t['fall'] for t in ts):guide+='跌倒保留终止帧。'
    text(d,34,873,guide,16,DIM,width=1532)
    return bg

def timeline(d,cam,ticks,k,ts,hold):
    start,end=ticks[0],ticks[-1]
    x0,x1=34,1341
    scale=(x1-x0)/(end-start+1)
    xx=lambda q:round(x0+(q-start)*scale)
    for a,b,label in cam['phases']:
        if b<=start or a>end:continue
        active=a<=k<b
        if active:text(d,1060,65,label,21,MINT,'strong',width=104)
        left=xx(max(a,start));right=xx(min(b,end+1))-2
        if right-left<2:continue
        d.rounded_rectangle((left,775,right,810),radius=min(5,(right-left)//2),
                            fill='#1a494c' if active else '#202e43')
        if right-left>=font(16,'strong').getlength(label)+8:
            text(d,(left+right)/2,792,label,16,MINT if active else SOFT,'strong','mm')
    d.line((x0,812,xx(k),812),MINT,3)
    d.line((xx(k),774,xx(k),815),TEXT,2)
    for a,b in cam['pulses']:
        if a>end or b<=start:continue
        d.rectangle((xx(max(a-1,start)),811,xx(min(end,b-1)),816),PINK)
    if hold:
        label='末帧停留' if all(k>=t['end'] for t in ts) else '片段停留'
        text(d,1566,792,label,18,SOFT,'normal','rm')
    else:text(d,1566,792,f'{k*DT:.2f} / {end*DT:.2f} s',20,SOFT,'mono','rm')
    if not cam['pulses']:return
    # Pulse sample k records the force applied to (k-1, k]; time is relative to its start.
    before=[(a,b) for a,b in cam['pulses'] if a<=k]
    a,b=before[-1] if before else cam['pulses'][0]
    rel=(k-a+1)*DT
    active=a<=k<b
    d.rounded_rectangle((787,47,978,84),8,fill='#542c29' if active else '#242433')
    label=f'受推  {np.linalg.norm(cam["push"][k]):.0f} N' if active else (
          f'距受推  {abs(rel):.2f} s' if rel<=0 else f'受推起  +{rel:.2f} s')
    text(d,882,65,label,18,PINK if active else '#ffc3ac','strong','mm')

def diagnostics(d,x,t,k,cam,ticks):
    tilt=t['tilt'][k]
    text(d,x+14,709,f'{tilt:.1f}°',23,TEXT if tilt<20 else PINK,'num')
    if cam['counter']=='step':
        event=t['pair']
        if event.get('step_t') is None or k<event['step_t']:
            text(d,x+112,709,'—',23,SOFT,'num')
        else:
            value=f"+{event['step_world_cm']:.1f}"
            text(d,x+112,709,value,22,MINT,'num')
            text(d,x+116+font(22,'num').getlength(value),712,'cm',15,SOFT,'num')
    elif cam['counter']=='arm' or (cam['counter']=='momentum' and cam['cues']):
        v=f"{t['gesture_error'][k]:.1f}°" if int(t['cue'][k]) else '—'
        text(d,x+112,709,v,23,TEXT,'num')
    else:
        v=t['miss'][k]
        value=f'{v:.1f}' if v<100 else f'{v:.0f}'
        text(d,x+112,709,value,23,TEXT,'num')
        text(d,x+116+font(23,'num').getlength(value),712,'cm',15,SOFT,'num')
    for side in (0,1):
        y=687+side*26
        active=t['contact'][k,side]
        d.ellipse((x+253,y-5,x+263,y+5),fill=FEET[side] if active else None,outline=FEET[side])
    xx=spanx(x,ticks,k)
    d.line((xx,677,xx,724),TEXT,2)

def highlight(stage,t,k,cam):
    photo=stage.robot(t,k,cam)
    pair=t['pair']
    hit=pair.get('step_t')
    if cam['upper'] or hit is None or not hit<=k<hit+23:return photo
    f=0 if pair['step_foot']=='left' else 1
    from surface112 import ground
    xy=t['feet'][hit,f,:2]
    px,py=stage.project(np.r_[xy,ground(t,*xy)+.005])
    # The ring stays at the recorded touchdown site, not at the moving ankle.
    d=ImageDraw.Draw(photo)
    r=29 if cam['close'] else 21
    d.ellipse((px-r,py-r*.42,px+r,py+r*.42),outline='#062036',width=4)
    d.ellipse((px-r,py-r*.42,px+r,py+r*.42),outline=MINT,width=2)
    return photo


def event_tag(d,t,x,k,cam):
    pair=t['pair']
    if not pair or (k==t['end'] and t['fall']):return
    hit=pair.get('step_t')
    if hit is not None and hit<=k<hit+38 and not cam['upper']:
        label=('左脚' if pair['step_foot']=='left' else '右脚')+f"落地  +{pair['step_delay_s']:.2f} s"
        sub='沿推力方向调整'
    elif k>=pair['start']+135 and pair.get('same_cue_resumed'):
        label='原手势继续达标'
        sub='行进与动作通过复核'
    elif pair.get('confirmed') is not None and k>=pair['confirmed']:
        label='恢复确认'
        sub=f"撤力后 {pair['recovery_s']:.2f} s"
    else:return
    y=219 if cam['close'] else 156
    d.rounded_rectangle((x+13,y,x+171,y+55),6,fill='#102938',outline='#3a786f',width=1)
    text(d,x+24,y+16,label,16,MINT,'strong',width=140)
    text(d,x+24,y+39,sub,14,SOFT,width=140)


def momentum(d,x,t,i,cam,ticks,tint):
    # Plot the entire chapter for reference, highlighting only the measured interval.
    a,b=ticks[0],ticks[-1]
    end=min(b,t['end'])
    if end<a:return
    left=x+cam['width']-168
    top=217 if cam['close'] else 155
    d.rounded_rectangle((left,top,left+156,top+95),7,fill='#0c172a',outline='#375270')
    text(d,left+10,top+15,'全身角动量',14,SOFT)
    text(d,left+145,top+15,'kg·m²/s',13,DIM,'num','rm')
    text(d,left+10,top+38,f"{t['magnitude'][i]:.2f}",23,tint,'num')
    scale=cam['momentum_scale']
    text(d,left+146,top+39,f'量程  {scale:.1f}',13,DIM,'normal','rm')
    x0,y0=left+11,top+84
    xx=lambda k:x0+134*(k-a)/(b-a)
    yy=lambda v:y0-29*v/scale
    d.line((x0,y0,x0+134,y0),'#374e67',1)
    for j,k in cam['pulses']:
        if k<a or j>b:continue
        d.rectangle((xx(max(j-1,a)),y0-29,xx(min(k-1,b)),y0),fill='#673a38')
    pts=[(xx(k),yy(v)) for k,v in enumerate(t['magnitude'][a:end+1],a)]
    d.line(pts,fill='#526477',width=1)
    if i>a:d.line(pts[:i-a+1],fill=tint,width=2)
    px,py=pts[i-a]
    d.line((px,y0-29,px,y0),fill='#aeeae0',width=1)
    d.ellipse((px-2.7,py-2.7,px+2.7,py+2.7),fill='#eef6ff')

def preview_cue(d,x,cam,i):
    next_cue=next(((a,cue) for a,cue in cam['notices'] if a-12<=i<a),None)
    if not next_cue:return False
    a,cue=next_cue
    y=282 if cam['close'] else 155
    d.rounded_rectangle((x+12,y,x+166,y+60),7,fill='#102e31',outline='#458d82')
    text(d,x+23,y+17,f'预告   −{(a-i)*DT:.2f} s',16,MINT,'strong')
    text(d,x+23,y+41,'即将'+cue,16,TEXT)
    return True

def render(stage,bg,case,cam,ts,ticks,cmd,cache,k,hold=False):
    im=bg.copy()
    d=ImageDraw.Draw(im)
    v,w=cmd[k]
    text(d,1385,66,f'{v:.2f} m/s   {w:+.2f} rad/s',18,SOFT,'mono','rm')
    h=cam['human'];width=cam['width']
    if h:
        x=cam['xs'][0]
        i,cycle,status=source_index(h,k*DT)
        if hold:status='停留'
        if cache[3][0]!=i:cache[3]=(i,stage.human(h,i,cam))
        paste(im,cache[3][1],x,width)
        label=('踉跄行走' if not hold else '停留') if h.get('stumble') else h['name']+'  ·  '+status
        text(d,x+width-14,121,label,15,ORANGE,'strong','rm',width=108)
        if h.get('stumble'):
            text(d,x+13,706,f"{cam['trunk'][i]:.1f}°",25,ORANGE,'num')
            show_metric(d,x+137,706,cam['plane_speed'][i],'m/s',TEXT,2)
            show_metric(d,x+261,706,h['fps'],'Hz',TEXT,0)
            d.rounded_rectangle((x+11,156,x+185,188),6,'#392e2a')
            text(d,x+98,171,'真人独立记录',16,ORANGE,'strong','mm')
        text(d,x+14,740,'原片时刻',15,DIM)
        text(d,x+width-14,740,'%.3f / %.3f s     120 Hz'%((h['first']+i)/h['fps'],h['last']/h['fps']),16,ORANGE,'mono','rm')
    for j,t in enumerate(ts):
        x=cam['xs'][j+int(bool(h))]
        i=min(k,t['end'])
        msg,ink=base.status(t,i,i==t['end'])
        if i==t['end'] and t['fall']:msg=f'跌倒   {i*DT:.2f} s'
        text(d,x+width-14,121,msg,17,ink,'strong','rm',width=118)
        if cache[j][0]!=i:cache[j]=(i,highlight(stage,t,i,cam))
        paste(im,cache[j][1],x,width)
        if cam['close']:
            for side,col in enumerate(FEET):
                px=x+15 if not side else x+width-15
                rect=(x+10,154,x+166,212) if not side else (x+width-166,154,x+width-10,212)
                d.rounded_rectangle(rect,4,'#152338')
                for z,value in enumerate(t['clearance'][i,side]):
                    name=('左','右')[side]+('脚跟','前掌')[z]
                    text(d,px,169+z*23,f'{name}  {1000*value:.1f} mm',15,col,'normal','rm' if side else 'lm')
        if h and h.get('stumble'):
            text(d,x+13,706,f"{t['tilt'][i]:.1f}°",25,ACCENT[j],'num')
            show_metric(d,x+137,706,np.linalg.norm(t['track'][i,5:7]),'m/s',TEXT,2)
            show_metric(d,x+261,706,t['miss'][i],'cm',TEXT,1)
        if not h:
            diagnostics(d,x,t,i,cam,ticks)
            if cam['counter']=='momentum' and 'timings' not in case and not case.get('shoulder'):momentum(d,x,t,i,cam,ticks,ACCENT[j])
            preview=(cam['anticipate'] and (j==2 or (j==1 and cam.get('range')))
                     and i<t['end'] and preview_cue(d,x,cam,i))
            if cam['close'] or not preview:event_tag(d,t,x,i,cam)
            if 'timings' in case:
                timing=case['timings'][j]
                color=ACCENT[j] if timing<20 else PINK
                d.rounded_rectangle((x+width-210,155,x+width-12,212),6,fill='#101c32',outline='#3a506f')
                text(d,x+width-24,171,'中位决策耗时',15,SOFT,'normal','rm')
                text(d,x+width-24,195,f'{timing:.3f} ms',18,color,'strong','rm')
            if case.get('shoulder'):
                q=t['qpos'][i]
                open_angle=math.degrees(.5*(q[23]-q[30]))
                d.rounded_rectangle((x+width-165,155,x+width-12,212),6,fill='#101c32',outline='#3a506f')
                text(d,x+width-25,171,'双肩平均外展',15,SOFT,'normal','rm')
                text(d,x+width-25,195,f'{open_angle:.1f}°',19,ACCENT[j],'strong','rm')
        loadbar(d,x,width,t['load'][i] if i else None)
        if np.linalg.norm(t['push'][i])>.01 and k==i:
            d.rectangle((x,145,x+width-1,145+H-1),outline=PINK,width=3)
        if i==t['end'] and t['fall']:
            d.rounded_rectangle((x+14,157,x+129,191),5,fill='#5d3034')
            text(d,x+71,173,'终止帧',16,'#ffd8c5','strong','mm')
    timeline(d,cam,ticks,k,ts,hold)
    return im
