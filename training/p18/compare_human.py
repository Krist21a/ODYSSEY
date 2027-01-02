"""Supplementary kinematics explainer. Draw only measured human and recorded G1 samples."""
from space18 import *
from cinema_signals import pivots
from PIL import Image,ImageDraw,ImageFont
import subprocess,imageio_ffmpeg as ff
W,H=1440,810
WHITE='#f1f5fd';DIM='#a7b6cd';LEFT='#a898ff';RIGHT='#60e8cc';BONE='#d9e3f4';GOLD='#ffc38a'
S=2
@lru_cache(maxsize=40)
def font(sz,bold):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',sz*S)
def label(d,x,y,s,size,fill=WHITE,bold=False,anchor='lm'):
    d.text((x*S,y*S),s,font=font(size,bold),fill=fill,anchor=anchor)
def path(d,pts,c,width):
    d.line([tuple(int(round(v*S)) for v in p) for p in pts],c,width=max(1,round(width*S)),joint='curve')
def dot(d,p,r,c,fill=None):
    x,y=p;d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill or c,c,width=3)
def collect():
    human=np.load(HERE/'rawhuman/08_04.npz')
    p=human['local'].copy()
    p[:,:,2]+=human['world'][:,0,None,2]
    h=np.linalg.norm(human['world'][-1,0,:2]-human['world'][0,0,:2])/human['time'][-1]
    results=[p]
    axes=[np.array([43,122,201,280,360])]
    speed=[h];freq=[4*60*120/(360-43)]
    model=environment('flat').model;d=mj.MjData(model)
    for m in ['p17e','actor18']:
        z=np.load(EVAL/f'traces/1790006_{m}.npz')
        q=z['qpos']
        pos=pivots(model,d,q,q[:,7:])[:,[0,11,12,13,14,15,16,17,18,1,2,3,4,5,7,8,9]]
        pos[:,:,:2]-=pos[:,:1,:2].copy()
        yaw=z['track'][:,3,None]
        x=pos[:,:,0].copy();y=pos[:,:,1].copy()
        pos[:,:,0]=x*np.cos(yaw)+y*np.sin(yaw);pos[:,:,1]=y*np.cos(yaw)-x*np.sin(yaw)
        results.append(pos)
        row=next(x for x in load(EVAL/'episodes.json') if x['method']==m and x['seed']==1790006)
        speed.append(row['mean_forward_mps']);freq.append(row['cadence'])
        sep=np.convolve(z['feet'][:,0,0]-z['feet'][:,1,0],np.ones(5)/5.,'same')
        peaks=np.array([i for i in range(75,180) if abs(sep[i])>.07 and abs(sep[i])==abs(sep[i-6:i+7]).max()])[:5]
        assert len(peaks)==5 and sep[peaks[0]]>0
        axes.append(peaks)
    return results,axes,speed,freq
def chart(mode,data,indices,speed,freq):
    img=Image.new('RGB',(W*S,H*S),'#0b1120');d=ImageDraw.Draw(img)
    label(d,37,32,'ASTERIA    /    P1.8        MOTION LAB',17,RIGHT,True)
    label(d,1403,32,'02    /    步态对齐' if mode else '01    /    原始时间',17,DIM,True,'rm')
    label(d,36,83,'同一侧的脚迈到最前时，双手在哪里？' if mode else '真人与 G1 的步频差距还有多大？',32,WHITE,True)
    label(d,1404,84,'按双脚前后间距峰值对齐，四步慢放' if mode else '按真实时间播放，各自跟随骨盆',18,GOLD,False,'rm')
    for j,name in enumerate(['真人   /   CMU 08_04','G1   /   P1.7E','G1   /   P1.8']):
        x=32+464*j
        d.rounded_rectangle((x*S,124*S,(x+448)*S,700*S),14*S,'#152037','#243655',S)
        label(d,x+23,161,name,24,WHITE,True)
        label(d,x+23,202,f'{speed[j]:.2f} m/s    ·    {freq[j]:.0f} 步 / 分钟',19,DIM)
        for y in [260,360,460,560]:
            path(d,[(x+25,y),(x+423,y)],'#243450',1)
        path(d,[(x+224,236),(x+224,576)],'#2d3e58',1)
        path(d,[(x+24,576),(x+424,576)],'#40516c',1.4)
        label(d,x+23,607,'左脚踝与右脚踝的前后间距',15,DIM)
        pts=data[j][indices[j]]
        sep=pts[:,3,0]-pts[:,7,0]
        path(d,[(x+24,653),(x+424,653)],'#415471',1.)
        path(d,np.c_[np.linspace(x+24,x+424,len(sep)),653.-48.*sep],RIGHT if j==2 else LEFT if j==1 else BONE,1.9)
    dot(d,(50,739),5,LEFT);label(d,66,739,'左侧',17,DIM)
    dot(d,(153,739),5,RIGHT);label(d,169,739,'右侧',17,DIM)
    label(d,268,739,'脚踝间距曲线同量程。骨架按各自站高缩放，保留动作幅度比例。',18,WHITE)
    label(d,39,781,'CMU Graphics Lab  ·  NSF EIA-0196217  ·  BVH by Bruce Hahne      /      G1 仿真记录 1790006      /      真人和 G1 的速度不同',15,DIM)
    return img
def skeleton(d,x,p,scale,base):
    v=np.column_stack([x+224.+scale*(.94*p[:,0]+.34*p[:,1]),576.-scale*(p[:,2]-base)+.03*scale*p[:,1]])
    def part(ids,c,w):
        path(d,v[ids],c,w)
        for a in ids:dot(d,v[a],w*.54,c)
    part([0,1,2,3,4],LEFT,10);part([11,12,13],LEFT,8)
    part([1,0,5],BONE,9);part([0,9,10],BONE,11);part([11,9,14],BONE,9)
    dot(d,v[10],16,BONE,'#2f4264')
    part([0,5,6,7,8],RIGHT,10);part([14,15,16],RIGHT,8)
    for id,c in [(3,LEFT),(13,LEFT),(7,RIGHT),(16,RIGHT)]:dot(d,v[id],6.1,c,WHITE)
def main():
    data,axes,speed,freq=collect()
    out=EVAL/'Human_G1.mp4'
    ffmpeg=ff.get_ffmpeg_exe()
    fps=25;total=0
    proc=subprocess.Popen([ffmpeg,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(fps),'-i','-','-an','-vcodec','libx264','-preset','fast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    for mode,N in [(0,100),(1,200)]:
        if not mode:indices=[np.arange(N)*4.8,55.+np.arange(N)*2.,55.+np.arange(N)*2.]
        else:indices=[np.interp(np.linspace(0.,4.,N),np.arange(5),x) for x in axes]
        indices=[x.round().astype(int) for x in indices]
        still=chart(mode,data,indices,speed,freq)
        for i in range(N):
            img=still.copy();d=ImageDraw.Draw(img)
            for j,r in enumerate(data):
                x=32+464*j
                k=indices[j][i]
                ground=np.percentile(r[:,[3,4,7,8],2],1)
                scale=300./(np.median(r[:,10,2])-ground)
                skeleton(d,x,r[k],scale,ground)
                phase=i/(N-1)
                pos=x+24+phase*400
                path(d,[(pos,617),(pos,689)],WHITE,1.3)
                label(d,x+422,607,f'{(r[k,3,0]-r[k,7,0])*100:+.1f} cm',15,WHITE,False,'rm')
            label(d,1400,739,('第 '+str(min(4,1+int(4*i/N)))+' 步   /   4') if mode else f'{i/fps:.2f} s',18,GOLD,True,'rm')
            small=img.resize((W,H),Image.Resampling.LANCZOS)
            if mode and i==3:small.save(EVAL/'human.png')
            proc.stdin.write(small.tobytes());total+=1
    proc.stdin.close();assert proc.wait()==0
    n,dur=ff.count_frames_and_secs(str(out));assert n==total
    summary=dict(frames=n,duration_s=dur,speed=speed,cadence=freq,events=[x.tolist() for x in axes],
                 source='08_04 / 1790006',sha256=digest(out))
    save(EVAL/'human.json',summary);print(summary)
if __name__=='__main__':main()
