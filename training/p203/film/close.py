"""P2.0.3 contact close-ups. Every 50 Hz control state shown once at 25 fps."""
from make import *
from math import radians,tan
import make
F=OUT/'ReachAndReturn.mp4'
N=500
ANCHOR=125
SNAPS=[36,113,132,144,188,262,305,327,385,431,482]
DEP=['p203/film/close.py','p203/film/make.py','p201/film201.py','p202/lab/force.py','p202/lab/metrics.py','p20/arm/audit.py','p116/cabinet.py']
def process(A):
    for a in A:
        r=a['stats']
        start=round(r['door_contact']*50)-ANCHOR
        assert start>=0 and start+N<=909
        a['first']=start
        a['frame']=round(r['operation_start']*50)
        a['shift']=a['comx']-a['comx'][a['frame']]
        a['touch']=np.vstack([np.zeros(2),a['contacts2'][1:].reshape(-1,10,2).max(1)])
        a['zero']=a['frame']-start
        assert 0<a['zero']<ANCHOR
        assert start+N>round(r['end_sec']*50)
        # Document the exact times for the markers and scalar readouts.
        a['mark']={}
        for key in ('operation_start','door_contact','door_open','lever_contact','power_on','end_sec'):
            i=round(50*r[key])
            a['mark'][key]=dict(record_s=r[key],sample=i,frame=i-start,pitch_deg=a['pitch'][i],com_cm=a['shift'][i],gap_cm=a['sep'][i])
        assert a['mark']['door_contact']['frame']==ANCHOR
    return A

def project(cam,w,h,pt):
    eye,c,vf=cam
    f=norm(c-eye);r=norm(np.cross(f,[0,0,1.]));u=np.cross(r,f)
    delta=pt-eye
    k=h/(2*tan(radians(.5*vf))*(f@delta))
    return np.array([w*.5,h*.5])+k*np.array([r@delta,-u@delta])

def trace_axis(pic,a,i,cam):
    # Translate the two 3-D unit vectors together, away from the arm.
    # No angular amplification. Lines are for orientation, not force magnitude.
    x=a['centers'][i]+np.array([-.20,-.060,-.06])
    q=project(cam,*pic.size,x)
    p=project(cam,*pic.size,x+.405*a['axis'][i])
    up=project(cam,*pic.size,x+np.array([0.,0.,.405]))
    dr=ImageDraw.Draw(pic)
    for v in range(0,24,2):
        dr.line([tuple(q+(up-q)*w/24) for w in (v,v+1)],fill='#c4d7e0',width=2)
    dr.line((tuple(q),tuple(p)),fill=TEAL,width=4)
    for pos in (q,p):
        xx,yy=pos
        dr.ellipse((xx-4,yy-4,xx+4,yy+4),fill=TEAL)
    return pic

def status(a,tick):
    events=a['stats']
    t=tick/50
    if t<events['operation_start']:return '收步'
    if t<events['door_contact']:return '伸手'
    if t<events['door_open']:return '开门'
    if t<events['lever_contact']:return '移向拨杆'
    if t<events['power_on']:return '拨杆'
    if t<events['end_sec']:return '复电后撤手'
    return '稳站'

def chart(d,x,y,a,key,now,rng,color):
    # Raw trajectory with the unplayed portion faintly visible. Shared scaling.
    i0=a['first']+a['zero']
    n=N-a['zero']
    v=a[key][i0:i0+n]
    fx=np.linspace(x+1,x+604,n)
    fy=y+60-60*(v-rng[0])/(rng[1]-rng[0])
    zy=y+60+60*rng[0]/(rng[1]-rng[0])
    d.line((x,zy,x+607,zy),fill='#344754')
    for e in ('door_contact','lever_contact','power_on'):
        tx=fx[a['mark'][e]['frame']-a['zero']]
        d.line((tx,y,tx,y+62),fill=LINE,width=2)
    d.line(list(zip(fx,fy)),fill='#39515f',width=2)
    if now>=i0:
        j=now-i0;px,py=fx[j],fy[j]
        if j:d.line(list(zip(fx[:j+1],fy[:j+1])),fill=color,width=3)
        d.line((px,y,px,y+62),fill=FAINT,width=1)
        d.ellipse((px-5,py-5,px+5,py+5),fill=color)

def scales(A):
    ans=[]
    for key in ['pitch','shift']:
        v=np.concatenate([a[key][a['frame']:a['first']+N] for a in A])
        ans.append((min(-1,np.floor(v.min()-.35)),max(1,np.ceil(v.max()+.35))))
    return ans

def render_frame(stage,A,f,span):
    im=Image.new('RGB',(W,H),BG);d=ImageDraw.Draw(im)
    text(d,30,44,'ASTERIA',31,INK,True)
    text(d,202,44,'/    FIRST LIGHT     +     P2.0.3',23,FAINT)
    text(d,960,43,'前倾、接触与重心回收',33,TEAL,True,anc='mm')
    text(d,1889,44,f'慢放  0.5×     /     触门对齐   {(f-ANCHOR)/50:+.2f} s',23,INK,anc='rm')
    d.line((30,84,1890,84),fill=LINE,width=2)
    for j,a in enumerate(A):
        x=30+j*626
        tick=a['first']+f
        state=status(a,tick);on=bool(a['power2'][10*tick,1])
        caption(d,j,x,608,state,lit=on)
        # For every recorded rig, use the same absolute view. No image warping.
        cam=angle(np.array([stage.x-.218,-.020,.951]),-113.,2.31,4.,28.6)
        pic=trace_axis(stage.get(a,tick,cam),a,tick,cam)
        im.paste(pic,(x,159))
        d.rounded_rectangle((x+10,170,x+145,210),radius=5,fill='#233744')
        text(d,x+18,192,f'{tick*.02:05.2f} s',22,INK,num=True)
        contact=a['touch'][tick]
        k=int(np.argmax(contact))
        hot=contact[k]>=.10
        msg=(['门','杆'][k]+'    ' if hot else '接触    ')+f'{contact[k]:.2f} N'
        d.rounded_rectangle((x+430,170,x+597,210),radius=5,fill='#233744')
        text(d,x+588,192,msg,22,GOLD if hot else INK,hot,anc='rm')
        for b,(key,label,unit,col) in enumerate([('pitch','躯干前倾','°',TEAL),('shift','质心前移',' cm',GOLD)]):
            y=780+110*b;val=a[key][tick]
            text(d,x+2,y,label,23,col,True)
            now=(f'{val:+.2f}'+unit) if key=='pitch' or tick>=a['frame'] else '等待起点'
            text(d,x+606,y,now,24,col,True,anc='rm')
            chart(d,x,y+25,a,key,tick,span[b],col)
    footnote(d,'绿线与躯干平行，虚线竖直。黄色为相对操作开始时的质心前移，基准随双脚中点移动。','力值取过去 20 ms 的接触峰值')
    return im

def emit(A,sc,preview=False):
    span=scales(A)
    stage=Stage(sc,608,580)
    try:
        for f in range(N):
            if preview and f not in (36,125,147,255,313,410,482):continue
            yield f,render_frame(stage,A,f,span)
    finally:stage.close()

def info(A):
    return dict(fps=FPS,frames=N,seconds=N/FPS,speed=.5,width=W,height=H,scales=scales(A),
      hashes={p:sha(T/p) for p in DEP},notes=[
          'One camera. Cols sync at the nearest 20 ms sample to first door contact. One original tick per frame.',
          'Timing is relative to door contact. Per-panel seconds are absolute simulation times.',
          'Teal axis is parallel to torso_link +Z, translated into free space. Dashed vector is the vertical.',
          'Angle = atan2(torso Z.x, torso Z.z). +X forward. Angle is not an estimate from the 2D image.',
          'Yellow curve = change in (CoM x minus the mean of eight foot sphere x coordinates) since operation_start.',
          'Each graph spans its operation_start through its last displayed tick. Curves are not filtered.',
          'Peak maximum of door/lever palm normal loads (10 preceding 2 ms ticks). No force amplification.'],
      movie_inputs=[dict(tag=NAMES[j],recording=a['path'],sha256=a['hash'],events=a['mark'],force_sha256=a['sha_force']) for j,a in enumerate(A)],
      source_ticks=[[a['first']+f for a in A] for f in range(N)])

def check(A,p=F):
    meta=read(OUT/'close_sources.json')
    assert meta==json.loads(json.dumps(info(A)))
    for a,v in zip(A,meta['movie_inputs']):
        assert sha(T/v['recording'])==v['sha256']
        assert abs((a['first']+ANCHOR)/50-v['events']['door_contact']['record_s'])<=.010001
    b=subprocess.run([FF,'-hide_banner','-i',str(p)],capture_output=True).stderr.decode('utf8','ignore')
    for s in ('20.00','1920x1080','25 fps','h264','yuv420p','bt709'):assert s in b
    buf=subprocess.check_output([FF,'-v','error','-xerror','-i',str(p),'-an','-vf','scale=160:90:flags=area:in_color_matrix=bt709:out_range=full','-f','rawvideo','-pix_fmt','rgb24','-'])
    rgb=np.frombuffer(buf,np.uint8).reshape(-1,90,160,3)
    refs=npz(OUT/'close_reference.npz')['rgb']
    assert refs.shape==rgb.shape==(N,90,160,3)
    errs=np.abs(rgb.astype(np.int16)-refs).mean((1,2,3))
    assert errs.max()<4.
    return dict(frames=N,seconds=N/FPS,fps=FPS,width=W,height=H,codec='h264 yuv420p bt709',sha256=sha(p),
        sources_sha256=sha(OUT/'close_sources.json'),thumbnail_mae=float(errs.mean()),worst_mae=float(errs.max()),
        sampled_sha256={str(k):sha(OUT/f'close_{k:03d}.jpg') for k in SNAPS})

def encode_detail(A,sc):
    out=OUT/'detail_working.mp4'
    cmd=[FF,'-nostdin','-v','error','-y','-f','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r','25',
        '-i','pipe:0','-an','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709',
        '-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-threads','3','-crf','14','-g','50',
        '-preset','fast','-movflags','+faststart',str(out)]
    enc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    refs=[];t0=time.monotonic()
    try:
        for f,im in emit(A,sc):
            refs.append(np.asarray(im.resize((160,90),Image.Resampling.BOX)))
            if f in SNAPS:im.save(OUT/f'close_{f:03d}.jpg',quality=97,subsampling=0)
            enc.stdin.write(im.tobytes())
            if not f%100:print('frames',f,round(time.monotonic()-t0,2),flush=True)
    finally:
        enc.stdin.close()
        assert enc.wait()==0
    np.savez_compressed(OUT/'close_reference.npz',rgb=np.array(refs))
    write('close_sources.json',info(A))
    qc=check(A,out)
    out.replace(F);write('close_qc.json',qc)
    print('verified',qc['frames'],qc['sha256'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--sample',action='store_true')
    ap.add_argument('--precache',action='store_true')
    opts=ap.parse_args()
    make.WARM=opts.precache
    make.SIGNATURE+=sha(Path(__file__))
    A,sc=data(OUT.parent/'run/movie.npz',opts.sample or make.WARM)
    process(A)
    if opts.check:assert check(A)==read(OUT/'close_qc.json');print('Verified close-ups',N)
    elif opts.sample:
        for f,im in emit(A,sc,True):
            text(ImageDraw.Draw(im),960,92,'LAYOUT ONLY / COLUMN 3 IS P202',20,'#ff8694',True,anc='mm')
            im.resize((1280,720),Image.Resampling.LANCZOS).save(OUT/f'test_close_{f}.jpg',quality=95)
    elif opts.precache:
        for f,im in emit(A,sc):
            if not f%100:print(f,flush=True)
    else:encode_detail(A,sc)
