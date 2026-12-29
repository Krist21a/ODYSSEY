"""H.264 comparison with 50 Hz source states and a second pass of the landing in slow motion."""
from film import *
from gallery import build

def text(draw,x,y,txt,size,fill=PAPER,bold=False,mono=False,anchor='lm'):
    draw.text((x,y),txt,fill,font=face(size,bold,mono),anchor=anchor)

def frame(st,c,ix,total,archives,k,last,slow=False,tail=False):
    out=Image.new('RGB',SIZE,'#08121f')
    draw=ImageDraw.Draw(out)
    text(draw,36,35,'A S T E R I A    /    G 1     +     P 1 . 6',17,TEAL,True,True)
    text(draw,1565,35,'MUJOCO    /    %02d  —  %02d     •     %d'%(ix+1,total,c['seed']),17,GRAY,True,True,'rm')
    text(draw,34,84,c['title'],34,PAPER,True)
    rate='末帧停留' if tail else '慢放  0.5 ×' if slow else '实时  1.0 ×'
    text(draw,1565,85,rate+'     %.2f s'%(k*.02),22,TEAL if slow else PAPER,True,anchor='rm')
    for j,(item,t) in enumerate(zip(c['tracks'],archives)):
        x=34+j*516
        r=item['row'];g=r['group']
        i=min(k,len(t['qpos'])-1)
        done=not r['survived'] and i==r['n']
        draw.rounded_rectangle((x,134,x+W,770),12,'#111f31',outline='#344357')
        col=[GRAY,'#cfbbff',TEAL][j]
        text(draw,x+18,163,'0'+str(j+1),20,col,True,True)
        text(draw,x+62,161,item['label'],22,PAPER,True)
        if g in ('grid','old','random'):
            center=(-.24,0);angle=103 if ix==0 else 118;dist=2.84;high=-18
        elif g in ('straight','slow'):
            center=(.41,0);angle=112;dist=3.07;high=-20
        elif g=='right':
            center=(.38,-.22);angle=121;dist=3.20;high=-30
        else:
            center=(.0,0);angle=120;dist=3.03;high=-28
        if last[j][0]!=i:
            shot=st.view(t['qpos'][i],center,angle,dist,high,t['push'][i],t['qpos'][:i+1,:2],t['feet'][i])
            last[j]=(i,shot)
        out.paste(last[j][1],(x,190))
        if done:
            marker='跌倒终止   %.2f s'%r['seconds']
        elif g in ('grid','old','random'):
            since=t['time'][i]-r['onset_s']-.099999
            if np.linalg.norm(t['push'][i])>0:marker='推力施加中'
            elif r['success'] and since>=r['recovery_s']:marker='已恢复    %.2f s'%r['recovery_s']
            elif since>=0:marker='推力已结束'
            else:marker='站立'
        elif i==r['n']:
            marker='达标并停稳' if r['success'] else '未达标'
        else:
            marker='起步前' if i<25 else ('停车指令' if i>=245 else '指令执行中')
        ac='#ffb08e' if done or marker=='未达标' else (TEAL if marker.startswith(('已恢复','达标')) else PAPER)
        draw.rounded_rectangle((x+12,202,x+211,239),8,'#0a1827')
        text(draw,x+23,219,marker,17,ac,True)
        if g in ('grid','old','random'):
            value='骨盆倾角  %4.1f°'%math.degrees(t['tilt_rad'][i])
        else:
            heading=np.degrees(t['angle'][i]-t['angle'][0])
            value='%.2f m    %+.1f°'%(t['dist'][i],heading)
        text(draw,x+17,734,value,21,col,True)
        for h,L in enumerate(['左足','右足']):
            xx=x+319+h*84;hit=t['contact'][i,h]
            draw.ellipse((xx,728,xx+13,741),fill=['#6bdbff',AMBER][h] if hit else None,outline='#8495a6')
            text(draw,xx+21,733,L,16,'#d7e3ef' if hit else '#7a8ea5')
    n=max(len(t['time']) for t in archives)-1
    draw.rounded_rectangle((34,795,1566,800),2,'#2b3c52')
    if k:draw.rectangle((34,795,34+int(k/n*1532),800),TEAL)
    text(draw,34,839,c['note'],20,'#dfe9f6')
    footer='左右足实心点表示触地    •    倾角按骨盆竖直轴计算    •    失稳后保持记录末帧' if c['tracks'][0]['row']['mode']=='push' else '实心点表示触地    •    数值显示机体前向累计位移和偏航角变化    •    地面格距 0.25 m'
    text(draw,35,876,footer,16,GRAY)
    return out

def tracks(c):
    arr=[]
    for it in c['tracks']:
        with np.load(OUT/it['path']) as data:
            t={k:data[k] for k in ['time','qpos','feet','tilt_rad','contact','push']}
        t['angle']=np.unwrap([yaw(x) for x in t['qpos']])
        a=(t['angle'][1:]+t['angle'][:-1])*.5
        v=np.diff(t['qpos'][:,:2],axis=0)
        ds=v[:,0]*np.cos(a)+v[:,1]*np.sin(a)
        if it['row']['mode']=='walk':ds[:25]=0
        t['dist']=np.r_[0,np.cumsum(ds)]
        arr.append(t)
    return arr

def main():
    seq=build()[:5]
    st=Stage()
    path=OUT/'G1_P16.mp4'
    ffmpeg=ff.get_ffmpeg_exe()
    cmd=[ffmpeg,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x900',
         '-r','25','-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast',
         '-crf','17','-threads','5','-movflags','+faststart',str(path)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    count=0;index=[]
    try:
        for ix,c in enumerate(seq):
            start=count/25.
            ar=tracks(c);end=max(len(t['time']) for t in ar)-1
            # At 0.5x every source sample is shown. No generated poses.
            schedule=list(range(0,end+1,2))
            if ix==0:
                schedule=list(range(0,36,2))+list(range(36,94))+list(range(94,end+1,2))
            if schedule[-1]!=end:schedule.append(end)
            last=[(-1,None)]*3
            for k in schedule:
                im=frame(st,c,ix,len(seq),ar,k,last,slow=ix==0 and 36<=k<94)
                if ix==0 and k in (52,64,124) or ix in (1,2,3) and k==220 or ix==4 and k==end:
                    im.save(OUT/f'case{ix+1}_{k}.png')
                p.stdin.write(im.tobytes());count+=1
            hold=frame(st,c,ix,len(seq),ar,end,last,tail=True).tobytes()
            for _ in range(17):p.stdin.write(hold);count+=1
            index.append(dict(case=c['title'],seed=c['seed'],begin_s=start,end_s=count/25.,frames=schedule,hold=17))
            print(c['seed'],count,flush=True)
    finally:
        st.close();p.stdin.close()
        if p.wait()!=0:raise RuntimeError('Encoding failed')
    read=ff.read_frames(str(path))
    meta=next(read)
    assert sum(1 for a in read)==count and tuple(meta['size'])==SIZE
    (OUT/'movie.json').write_text(json.dumps(dict(frames=count,fps=25,seconds=count/25.,segments=index),ensure_ascii=False,indent=1),encoding='utf8')
    print('decoded',count,'frames',count/25.,'s',path.stat().st_size,'bytes')
if __name__=='__main__':main()
