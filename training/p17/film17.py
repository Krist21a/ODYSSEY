"""Make the synchronized local film from the real sensor log without re-integrating."""
from stage17 import *
import csv
ACCENT='#a0f4da';LILAC='#cab4ff';GOLD='#ffc98e'
def label(d,x,y,t,size=20,col=PAPER,b=False,mono=False,anchor='lm'):
    d.text((x,y),t,fill=col,font=face(size,b,mono),anchor=anchor)
def data_for(item):
    with np.load(OUT/item['path']) as f:
        d={k:f[k] for k in ('qpos','time','track','push','contact','feet','cmd')}
        d['s']=json.loads(str(f['scenario']))
    t=d['track'];s=d['s']
    d['ref']=goal(s,np.repeat(t[:1],s['n']+1,axis=0))
    return d

def draw(st,item,index,n,scene,k,cache,paused=False):
    im=Image.new('RGB',SIZE,'#080f19')
    d=ImageDraw.Draw(im)
    s=scene[0]['s']
    label(d,38,34,'A S T E R I A    /    M O T I O N     L A B         G1   +   P1.7',17,ACCENT,True,True)
    label(d,1562,35,'SEED   %d      %02d   /   %02d'%(s['seed'],index+1,n),18,GRAY,True,True,'rm')
    label(d,38,87,item['title'],35,PAPER,True)
    label(d,1562,90,'%.2f m/s    %+.2f rad/s       μ %.2f       g %.2f m/s²'%(s['v'],s['w'],s['mu'],s['g']),21,'#c7dcec',True,False,'rm')
    kind=s['terrain']
    F=kind!='flat'
    for j,(row,t) in enumerate(zip(item['tracks'],scene)):
        x=38+774*j;col=LILAC if j==0 else ACCENT
        d.rounded_rectangle((x,135,x+W,772),14,fill='#132032',outline='#2c3d53')
        label(d,x+20,163,'A' if not j else 'B',24,col,True,True)
        label(d,x+59,162,row['label'],22,PAPER,True)
        i=min(k,len(t['time'])-1)
        q=t['qpos'][i];ref=t['ref']
        terminal=i==len(t['time'])-1
        fail=row['row']['reason']=='fall' and terminal
        if terminal:
            status=row['result']
        elif np.linalg.norm(t['push'][i])>.01:status='受推  %.0f N'%np.linalg.norm(t['push'][i])
        elif i<s['a']:status='静立'
        elif i>=s['b']:status='停车指令'
        else:status='行进中'
        label(d,x+W-18,162,status,18,GOLD if fail or terminal and not row['row']['success'] or '受推' in status else col,True,False,'rm')
        # Both lanes have the same lens. Movement is centred on the command, not the outcome.
        if F:
            centre=(min(1.09,.24+.87*ref[i,0]),0.)
            ang=102;dist=3.05;high=-20
        else:
            centre=(.46*ref[-1,0]+.10*ref[i,0],.52*ref[-1,1])
            ang=122 if s['w']<=0 else 110;dist=3.09;high=-22
        if cache[j][0]!=i:
            pic=st.view(q,centre,ang,dist,high,t['push'][i],t['qpos'][:i+1,:2],t['feet'][i],kind,
                ref[s['a']:s['b']+1] if not F else None)
            cache[j]=(i,pic)
        im.paste(cache[j][1],(x,191))
        u=t['track'][i];poserr=np.linalg.norm(u[:2]-ref[i,:2])
        value1=('前进  %.2f m'%(u[0]-t['track'][0,0])) if F else ('位置偏差  %.1f cm'%(poserr*100))
        label(d,x+19,739,value1,20,col,True)
        label(d,x+248,739,'倾角  %.1f°'%math.degrees(u[4]),19,PAPER)
        label(d,x+394,739,'偏航  %+.1f°'%math.degrees(u[3]-t['track'][0,3]),19,PAPER)
        for z,L in enumerate(['左','右']):
            xx=x+594+z*72;on=t['contact'][i,z]
            d.ellipse((xx,732,xx+14,746),fill=['#56d8ff','#ffc67c'][z] if on else None,outline='#b9c8d5')
            label(d,xx+23,739,L+'足',16,GRAY)
    end=max(len(t['time']) for t in scene)-1
    d.rounded_rectangle((38,798,1310,803),2,'#293c53')
    if k:d.rectangle((38,798,38+int(k/max(1,end)*1272),803),ACCENT)
    for at,imp,deg in s['pulses']:
        if at<end:d.rounded_rectangle((38+at/end*1272,794,38+min(end,at+5)/end*1272,807),3,GOLD)
    label(d,1562,801,'末帧停留' if paused else '%.2f  /  %.2f s'%(k*.02,end*.02),20,GRAY,True,not paused,'rm')
    label(d,38,838,item['note'],19,PAPER)
    label(d,38,876,'实心圆表示足底触地    ·    网格间距 25 cm    ·    跌倒后保留终止帧    ·    '+('障碍物按仿真尺寸绘制，通道墙体半透明' if F else '淡紫色为指令参考路径，青色为骨盆轨迹，进度条橙色段为受推时刻'),16,GRAY)
    return im
def main():
    plans=json.loads((OUT/'gallery.json').read_text(encoding='utf8'))['cases']
    scenes=[dict(z,tracks=[z['tracks'][0],z['tracks'][-1]]) for z in plans if z.get('video')]
    stage=Stage()
    dest=OUT/'G1_P17.mp4'
    cmd=[ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x900','-r','25',
         '-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast','-crf','17','-threads','5','-movflags','+faststart',str(dest)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    count=0;chapters=[]
    try:
        for j,case in enumerate(scenes):
            dt=[data_for(i) for i in case['tracks']]
            end=max(len(t['time']) for t in dt)-1
            last=[(-1,None)]*2
            frames=list(range(0,end+1,2))
            if frames[-1]!=end:frames.append(end)
            stop_time=min(len(t['time'])-1 for t in dt)
            representative=min(end,stop_time+18) if stop_time<end-20 else int(end*.58)
            snapshot=min(frames,key=lambda f:abs(f-representative))
            start=count/25.
            for k in frames:
                im=draw(stage,case,j,len(scenes),dt,k,last)
                if k==snapshot:im.save(OUT/f'frame_{j+1}.png')
                p.stdin.write(im.tobytes());count+=1
            still=draw(stage,case,j,len(scenes),dt,end,last,True).tobytes()
            for _ in range(15):p.stdin.write(still);count+=1
            chapters.append(dict(seed=case['seed'],from_s=start,to_s=count/25.,frames=frames,hold=15))
            print('segment',j+1,case['seed'],count,flush=True)
    finally:
        stage.close();p.stdin.close()
        if p.wait()!=0:raise RuntimeError('Encoder exited early')
    stream=ff.read_frames(str(dest))
    header=next(stream)
    assert tuple(header['size'])==SIZE and header['fps']==25 and sum(1 for f in stream)==count
    (OUT/'video.json').write_text(encode(dict(duration_s=count/25.,frames=count,chapters=chapters)))
    print('decoded',count,'frames',count/25.,'sec',dest.stat().st_size)
if __name__=='__main__':main()
