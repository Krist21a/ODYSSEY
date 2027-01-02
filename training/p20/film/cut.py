"""FIRST LIGHT. One continuous rollout at 25 Hz, then a 2 s title. No interpolation."""
import argparse,hashlib,json,math,subprocess,sys,time
from functools import lru_cache
from pathlib import Path
import numpy as np
import imageio_ffmpeg as ff
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent
ROOT=HERE
POST=HERE.parents[1]/'p114'/'post'
sys.path.insert(0,str(POST))
from cards114 import W,H,TOP,letterbox,stamp,shadow,lettering,intro,center,smooth
from cut114 import grade,read,framepath,sha,write
BIN=ff.get_ffmpeg_exe()
FPS=25;N=675
FILM=HERE/'FIRST_LIGHT.mp4'
AUDIO=HERE/'firstlight.wav'
REF=HERE/'reference.npz';QA=HERE/'master.json'
with np.load(HERE/'take.npz') as z:
    joint=z['device2'][:-1:20,1]
    on=z['power2'][:-1:20,1]
    trig=float(z['time2'][z['power2'][:,1]][0])
lit=int(np.where(on)[0][0])
assert len(joint)==len(on)==625 and lit==math.ceil(trig*25) and on[lit:].all()

def wipe(f):
    if 311<=f<360:return 0.
    if 293<=f<=310 or 360<=f<=377:
        u=(f-(293 if f<=310 else 360))/17.
        t=.38*u+.62*smooth(u)
        return 1.-t if f<=310 else t
    return 1.

def divide(left,right,f):
    boundary=round(W*wipe(f))
    if boundary==0:return right
    if boundary==W:return left
    under=left.copy()
    under.paste(right.crop((boundary,0,W,H)),(boundary,0))
    # At normal incidence, two full white pixels and only very faint blue fringing.
    x1=max(0,boundary-12);x2=min(W,boundary+12)
    d=np.abs(np.arange(x1,x2)+.5-boundary)
    layer=np.asarray(under.crop((x1,0,x2,H)),np.float32)
    alpha=np.where(d<1.,.985,.155*np.exp(-.5*(d/4.)**2))
    color=np.where((d<1.)[:,None],[249.,252.,255.],[165.,212.,248.])
    layer+=(color-layer)*alpha[:,None]
    under.paste(Image.fromarray(np.rint(layer).astype('uint8')),(x1,0))
    return under


def test():
    l=Image.new('RGB',(W,H),(27,42,52));r=Image.new('RGB',(W,H),(61,73,84))
    for f in range(293,378):
        x=round(W*wipe(f))
        a=np.asarray(divide(l,r,f))[367]
        if x>12:assert (a[:x-12]==[27,42,52]).all()
        if W-x>12:assert (a[x+12:]==[61,73,84]).all()
        if 0<x<W:assert np.sum(a[:,0]>224)==2
    assert np.all(np.diff([wipe(f) for f in range(293,311)])<0)
    assert np.all(np.diff([wipe(f) for f in range(360,378)])>0)

@lru_cache(maxsize=1)
def title():
    paper=Image.new('RGBA',(W,H),(0,0,0,255))
    center(paper,lettering('ASTERIA','GOTHIC.TTF',27,12,(219,175,117)),960,215)
    center(paper,lettering('FIRST LIGHT','GOTHIC.TTF',109,29,(176,197,207),(249,251,247)),960,348)
    center(paper,lettering('十二年后的第一束光','msyhl.ttc',34,11,(217,225,226)),960,485)
    center(paper,lettering('P2.0    /    Unitree G1    ·    MuJoCo simulation    /    Blender','segoeui.ttf',19,1.25,(127,147,159)),960,689)
    return paper.convert('RGB')
@lru_cache(maxsize=96)
def label(deg,active):
    tag=Image.new('RGBA',(410,94))
    ink=(229,235,238)
    center(tag,lettering('MuJoCo','segoeui.ttf',23,1.3,ink),102,47)
    p=ImageDraw.Draw(tag)
    p.line((180,37,180,57),fill=(153,169,181),width=2)
    center(tag,lettering('杆位','msyh.ttc',21,2,ink),232,47)
    center(tag,lettering(f'{deg:4.1f}°','consola.ttf',25,.4,ink),311,47)
    p.ellipse((366,41,378,53),fill=(255,182,89) if active else None,outline=(192,208,218),width=1)
    return shadow(tag)
def reel(f,a):
    assert 0<=f<N
    if f>=625:return Image.blend(Image.new('RGB',(W,H)),title(),smooth((f-624)/7.)*smooth((674-f)/7.))
    pic=None
    if not 311<=f<360:
        path=a.frames/f'{f:04d}.png'
        if a.wait:
            until=time.monotonic()+a.wait
            while not path.is_file() or path.stat().st_size<16 or not finished(path):
                if time.monotonic()>until:raise TimeoutError(str(path))
                time.sleep(.45)
        pic=grade(read(path),f)
    if f<84:
        if f<8:pic=pic.point(lambda v:round((.16+.84*smooth(f/8.))*v))
        stamp(pic,intro(),(78,43),smooth((f-6)/13.)*smooth((81-f)/13.))
    if 293<=f<378:
        raw=read(framepath(a.raw,f))
        alpha=smooth((f-298)/5.)*smooth((372-f)/5.)
        stamp(raw,label(max(0.,round(math.degrees(joint[f]),1)),bool(on[f])),(W-457,11),alpha)
        return divide(pic,raw,f)
    if f>=614:return pic.point(lambda v:round(smooth((625-f)/11.)*v))
    return pic
def finished(path):
    with path.open('rb') as stream:
        stream.seek(-8,2)
        return stream.read(4)==b'IEND'
def render(f,a):return letterbox(reel(f,a))
def ps(a,names):
    test()
    for f in names:
        if f<625 and not 311<=f<360 and not a.wait:framepath(a.frames,f)
        if 293<=f<378:framepath(a.raw,f)
def encoder(path,a):
    return [BIN,'-hide_banner','-v','error','-xerror','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
        '-r',str(FPS),'-i','pipe:0','-i',str(AUDIO),'-map','0:v:0','-map','1:a:0','-vf',
        'scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709','-c:v','libx264','-preset','fast',
        '-threads',str(a.threads),'-crf','14','-g','75','-profile:v','high','-level:v','4.1',
        '-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv',
        '-pix_fmt','yuv420p','-c:a','aac','-b:a','256k','-ar','48000','-ac','2','-t','27','-movflags','+faststart',
        '-metadata','title=ASTERIA / FIRST LIGHT','-metadata','comment=Unitree G1 | P1.15 simulation | ASTERIA P2.0',str(path)]
def proof(path,ref):
    # Decode the full video, compare the order and content of every frame to a
    # pre-encode thumbnail. FFmpeg scale also independently checks color metadata.
    pr=subprocess.run([BIN,'-hide_banner','-nostdin','-i',str(path)],capture_output=True)
    info=pr.stderr.decode('utf8','replace')
    for v in ('Duration: 00:00:27.00','Video: h264','yuv420p','1920x1080','25 fps','Audio: aac','48000 Hz','stereo'):
        if v not in info:raise ValueError((v,info))
    cmd=[BIN,'-v','error','-xerror','-nostdin','-threads','3','-i',str(path)]
    raw=subprocess.check_output(cmd+['-map','0:v:0','-an','-vf','scale=160:90:flags=area:in_color_matrix=bt709:out_range=full','-fps_mode','passthrough',
        '-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    fra=np.frombuffer(raw,np.uint8).reshape(-1,90,160,3)
    assert fra.shape==ref.shape==(N,90,160,3),fra.shape
    mae=np.mean(abs(fra.astype('int16')-ref),axis=(1,2,3))
    assert mae.max()<4.,(float(mae.max()),int(mae.argmax()))
    black=fra[:,:,:,:].max(axis=(1,2,3))<8
    assert not np.any(black[:614]),np.flatnonzero(black)
    upper=int(fra[:,:10].max());lower=int(fra[:,-10:].max())
    assert max(upper,lower)<=6,(upper,lower)
    aud=subprocess.check_output(cmd+['-map','0:a:0','-vn','-f','f32le','-acodec','pcm_f32le','pipe:1'])
    arr=np.frombuffer(aud,'<f4').reshape(-1,2)
    assert 48000*27<=len(arr)<48000*27+1024,len(arr)
    assert np.isfinite(arr).all() and .12<np.max(np.abs(arr))<1.0
    assert np.std(arr[-12000:])<.0035
    diff=np.diff(fra[:625,12:78].astype(np.int16),axis=0)
    return dict(frames=len(fra),width=1920,height=1080,aperture=[W,H],seconds=27,fps=25,
        codec='H.264 High, yuv420p BT.709',decoded_audio='AAC stereo 48000 Hz',audio_samples=int(len(arr)),
        audio_peak_dbfs=round(20*math.log10(float(abs(arr).max())),3),
        audio_tail_rms=float(np.std(arr[-12000:])),encode_thumbnail_mae=float(mae.mean()),
        worst_thumbnail_mae=float(mae.max()),worst_frame=int(np.argmax(mae)),
        decoded_matte_max=max(upper,lower),dark_indices=np.flatnonzero(black).tolist(),
        identical_thumbnails=np.flatnonzero(np.max(abs(diff),axis=(1,2,3))==0).tolist(),
        sha256=sha(path),mattes_px=TOP,wipe_x={str(i):round(W*wipe(i)) for i in range(293,378)})
def run(a):
    ps(a,range(N))
    if not AUDIO.is_file():raise OSError('Run foley.py first')
    target=FILM.with_name('firstlight.staging.mp4')
    ref=[];t=time.perf_counter()
    child=subprocess.Popen(encoder(target,a),stdin=subprocess.PIPE)
    try:
        for f in range(N):
            frame=render(f,a)
            if f in (55,100,158,199,266,302,348,357,369,425,522,609,649):
                frame.save(HERE/('title.png' if f==649 else f'still_{f:03d}.jpg'),quality=96,subsampling=0)
            if f==a.cover:frame.save(HERE/'cover.png')
            child.stdin.write(frame.tobytes())
            ref.append(np.asarray(frame.resize((160,90),Image.Resampling.BOX)))
            if f%75==74:print('Frame',f+1,'encoded',round(time.perf_counter()-t,2),'s',flush=True)
    finally:
        child.stdin.close()
        code=child.wait()
    assert code==0,code
    ref=np.array(ref,dtype=np.uint8)
    # Retain the failed encode and its comparison data if a late QC assertion fires.
    np.savez_compressed(HERE/'firstlight.staging.npz',rgb=ref)
    report=proof(target,ref)
    report.update(audio_file_sha256=sha(AUDIO),optics_sha256=sha(POST/'grade.json'),cover=a.cover,
        first_lit_frame=lit,power_time=trig,trace=sha(HERE/'take.npz'),bytes=target.stat().st_size,encode_time_s=round(time.perf_counter()-t,3))
    target.replace(FILM)
    (HERE/'firstlight.staging.npz').replace(REF)
    write(QA,report)
    print('Verified',report['frames'],'frames, 27 seconds, AAC stereo',FILM,report['sha256'],flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--frames',type=Path,default=ROOT/'frames')
    p.add_argument('--raw',type=Path,default=ROOT/'raw')
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--cover',type=int,default=602)
    p.add_argument('--wait',type=float,default=0.,help='Maximum seconds to wait per Blender plate')
    p.add_argument('--check',action='store_true')
    p.add_argument('--sample',nargs='+',type=int)
    a=p.parse_args()
    if a.check:
        test()
        with np.load(REF) as z:report=proof(FILM,z['rgb'])
        ma=json.loads(QA.read_text('utf8'))
        assert all(v==ma[k] for k,v in report.items())
        assert ma['trace']==sha(HERE/'take.npz') and ma['first_lit_frame']==lit
        assert ma['audio_file_sha256']==sha(AUDIO) and ma['optics_sha256']==sha(POST/'grade.json')
        print('Verified',report['frames'],report['seconds'],report['codec'],report['decoded_audio'],report['audio_peak_dbfs'],report['sha256'])
    elif a.sample:
        path=HERE/'preview'
        path.mkdir(exist_ok=True)
        for f in a.sample:render(f,a).save(path/f'view_{f:04d}.png')
    else:run(a)
if __name__=='__main__':main()
