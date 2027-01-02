"""P214. Two cinema replays on the original simulation clock. A uses the published II film closeup."""
import json,hashlib,sys,subprocess as sp,time,os
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
import numpy as np
F=Path(__file__).resolve().parent
B=F.parents[1]/'films/AfterTwelveYears_II'
V=F/'video';V.mkdir(exist_ok=True)
bin=ff.get_ffmpeg_exe()
old,new=(dict(np.load(p/'take.npz')) for p in (B,F/'run'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def font(file,n):return ImageFont.truetype(os.path.join(os.environ['WINDIR'],'Fonts',file),n)
title=font('msyhbd.ttc',37);tag=font('consolab.ttf',27);note=font('msyh.ttc',26);num=font('consola.ttf',28)
def start(name,w,h):
    return sp.Popen([bin,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-framerate','25','-i','pipe:0','-vf','scale=out_color_matrix=bt709,format=yuv420p','-c:v','libx264','-crf','15','-preset','fast','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-threads','3','-movflags','+faststart',str(V/(name+'.mp4'))],stdin=sp.PIPE)
def shots():
    reader=ff.read_frames(str(B/'Switchgear.mp4'),pix_fmt='rgb24')
    meta=next(reader);assert meta['size']==(1920,1080) and meta['fps']==25
    for _ in range(23):next(reader)
    for i in range(380,641):
        p=F/'plates'/f'{i:04d}.png'
        until=time.time()+240
        while not p.exists():
            if time.time()>until:raise TimeoutError(p)
            time.sleep(1)
        b=Image.open(p).convert('RGB')
        a=Image.frombytes('RGB',(1920,1080),next(reader)).crop((0,138,1920,942))
        wide=Image.new('RGB',(1536,864));wide.paste(b,(0,110))
        pair=Image.new('RGB',(1920,960),'#0b1017');d=ImageDraw.Draw(pair)
        for k,(img,label,tape,hue) in enumerate([(a,'固定手',old,'#abc8df'),(b,'五指灵巧手',new,'#8ce2c7')]):
            x=960*k;w,h=img.size
            c=w*(.45 if i<424 or i>=600 else .50);r=h*480/760
            pair.paste(img.resize((960,760),Image.Resampling.LANCZOS,box=(c-r,0,c+r,h)),(x,103))
            def put(dx,y,t,f,col='#edf2f6',anchor='lm'):d.text((x+dx,y),t,font=f,fill=col,anchor=anchor)
            put(42,51,'B  /' if k else 'A  /',tag,hue);put(126,49,label,title)
            put(907,51,'P2.1.4   /   10 DOF' if k else 'ASTERIA   /   II',tag,hue,'rm')
            assert abs(tape['time2'][i*20]-i/25)<1e-6
            power=tape['power2'][i*20,1]
            angle=np.rad2deg(tape['device2'][i*20,1])
            put(43,909,'拨杆',note,'#a9b6c2');put(127,911,f'{max(0,angle):4.1f}°',num)
            d.rounded_rectangle((249+x,905,573+x,912),3,'#2b3843')
            d.rounded_rectangle((249+x,905,250+x+int(322*np.clip(angle/31.23,0,1)),912),3,hue)
            put(910,909,'已复电' if power else '未复电',note,'#ffc97d' if power else '#a9b6c2','rm')
        d.line((959,0,959,960),'#10151b',4)
        yield i,pair,wide
    reader.close()
names=['Switch_AB','Switch_Dex']
procs=[start(names[0],1920,960),start(names[1],1536,864)]
refs=[[],[]]
for i,ab,wide in shots():
    for k,img in enumerate([ab,wide]):
        if i in (405,451,530,546,584,629):img.save(V/(names[k]+f'_{i}.jpg'),quality=95)
        refs[k].append(np.array(img.resize((64,32)),float))
        procs[k].stdin.write(img.tobytes())
for p in procs:p.stdin.close();assert p.wait()==0
for k,name in enumerate(names):
    movie=V/(name+'.mp4');r=ff.read_frames(str(movie),pix_fmt='rgb24');meta=next(r)
    diffs=[np.mean(abs(np.array(Image.frombytes('RGB',meta['size'],pixels).resize((64,32)),float)-refs[k][i])) for i,pixels in enumerate(r)]
    assert len(diffs)==261 and meta['fps']==25 and max(diffs)<6
    q=dict(frames=len(diffs),fps=25,max_error=max(diffs),seconds=261/25,sha256=sha(movie),new=sha(F/'run/take.npz'),old=sha(B/'Switchgear.mp4') if not k else None,first_time=15.2,last_time=25.6,first_power_new=563,first_power_old=580)
    print(name,q,flush=True);(V/(name+'.json')).write_text(json.dumps(q,indent=1))
