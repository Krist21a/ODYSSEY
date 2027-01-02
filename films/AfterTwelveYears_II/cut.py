"""ASTERIA / After Twelve Years. 740 native 25 Hz pictures from one physical take."""
import argparse,hashlib,json,math,subprocess,sys,time
from functools import lru_cache
from pathlib import Path
import numpy as np
import imageio_ffmpeg as ff
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent
ROOT=HERE
from plateio import W,H,TOP,letterbox,stamp,shadow,lettering,center,smooth,read,framepath,sha,write
BIN=ff.get_ffmpeg_exe()
FPS=25;N=740
FILM=HERE/'AfterTwelveYears.mp4'
AUDIO=HERE/'AfterTwelveYears.wav'
REF=HERE/'reference.npz';QA=HERE/'master.json'
from PIL import ImageFilter, ImageChops
from statistics import NormalDist
RES=Image.Resampling.LANCZOS
FIT=(W,H)
plan=json.loads((HERE/'plan.json').read_text('utf8'))
trig=next(x['film_s'] for x in plan['events'] if x['kind']=='power_on')
lit=plan['power_frame']
assert lit==math.ceil(trig*25) and plan['source']==sha(HERE/'take.npz')
@lru_cache(maxsize=20)
def grades(name):
    source=json.loads((HERE/'optics.json').read_text('utf8'))
    c=source['global']|source.get(name,{})
    lum=c.get('gain',1.0);power=c.get('power',1.0)
    balance=c.get('balance',[1.,1.,1.])
    lut=None if lum==power==1 and balance==[1.,1.,1.] else [round(min(255,255*lum*channel*((n/255)**power))) for channel in balance for n in range(256)]
    halo=[round(c['bloom']*255*(max(0,i-144)/111)**1.4) for i in range(256)]
    z=NormalDist()
    noise=np.array([round(128+c['grain']*z.inv_cdf((i+.5)/256)) for i in range(256)],np.uint8)
    return lut,halo,noise,c
LUMA=[round(255*smooth((v-2)/12)) for v in range(256)]
def grade(im,f):
    lut,glow,noise,c=grades("city" if f>=545 or 80<=f<190 else "near")
    pic=im.point(lut) if lut else im
    if c['bloom']:
        # A soft-knee, per-channel optical halo. Preserve highlights and blacks.
        src=pic.reduce(3).point(glow*3)
        soft=Image.blend(src.filter(ImageFilter.GaussianBlur(2.25)),src.filter(ImageFilter.GaussianBlur(8.0)),.42)
        pic=ImageChops.screen(pic,soft.resize(FIT,Image.Resampling.BILINEAR))
    if c['grain']:
        # Deterministic Gaussian quantiles. Monochrome grain on the photographed plate only.
        rng=np.random.default_rng(2188005+f)
        n=Image.fromarray(noise[rng.integers(0,256,(H,W),dtype=np.uint8)]).convert('RGB')
        pic=ImageChops.add(pic,n,scale=1.,offset=-128)
    if c['grain'] or c['bloom']:
        pic=Image.composite(pic,im,im.convert('L').point(LUMA))
    return pic

def wipe(f):
    if 451<=f<488:return 0.
    if 433<=f<=450 or 488<=f<=505:
        u=(f-(433 if f<=450 else 488))/17.
        t=.38*u+.62*smooth(u)
        return 1.-t if f<=450 else t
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
    for f in range(433,506):
        x=round(W*wipe(f))
        a=np.asarray(divide(l,r,f))[367]
        if x>12:assert (a[:x-12]==[27,42,52]).all()
        if W-x>12:assert (a[x+12:]==[61,73,84]).all()
        if 0<x<W:assert np.sum(a[:,0]>224)==2
    assert np.all(np.diff([wipe(f) for f in range(433,451)])<0)
    assert np.all(np.diff([wipe(f) for f in range(488,506)])>0)

@lru_cache(maxsize=1)
def typeplates():
    end=Image.new('RGBA',(W,H))
    gradient=np.clip((895-np.arange(W))/355,0,1)*.655
    end.putalpha(Image.fromarray(np.broadcast_to(np.rint(255*gradient).astype('uint8'),(H,W))))
    center(end,lettering('ASTERIA','GOTHIC.TTF',92,25,(182,201,215),(250,250,244)),421,327)
    center(end,lettering('AFTER TWELVE YEARS','GOTHIC.TTF',24,8,(239,199,147)),421,411)
    center(end,lettering('No one came back.','segoeui.ttf',30,2,(236,241,242)),421,534)
    intro=Image.new('RGBA',(560,90))
    center(intro,lettering('人类消失后的第十二年','msyhl.ttc',30,9,(239,244,246)),228,45)
    tag=Image.new('RGBA',(180,64))
    center(tag,lettering('MuJoCo','segoeui.ttf',23,1.4,(232,238,244)),90,32)
    return end,shadow(intro),shadow(tag)
def reel(f,a):
    assert 0<=f<N
    ending,prompt,tag=typeplates()
    pic=None
    if wipe(f)>0.:
        path=a.frames/f'{f:04d}.png'
        if a.wait:
            until=time.monotonic()+a.wait
            while not path.is_file() or path.stat().st_size<16 or not finished(path):
                if time.monotonic()>until:raise TimeoutError(str(path))
                time.sleep(.45)
        pic=grade(read(path),f)
    if f<7:pic=pic.point(lambda v:round((.20+.80*smooth(f/7))*v))
    if 80<=f<190:stamp(pic,prompt,(43,582),smooth((f-86)/16.)*smooth((181-f)/16.))
    if 433<=f<=505:
        raw=read(framepath(a.raw,f))
        stamp(raw,tag,(W-216,24),smooth((f-438)/5.)*smooth((500-f)/5.))
        return divide(pic,raw,f)
    if f>=647:stamp(pic,ending,(0,0),smooth((f-647)/20.))
    if f>=729:return pic.point(lambda v:round(smooth((739-f)/10.)*v))
    return pic
def finished(path):
    with path.open('rb') as stream:
        stream.seek(-8,2)
        return stream.read(4)==b'IEND'
def render(f,a):return letterbox(reel(f,a))
def ps(a,names):
    test()
    for f in names:
        if wipe(f)>0. and not a.wait:framepath(a.frames,f)
        if 433<=f<506:framepath(a.raw,f)
def encoder(path,a):
    return [BIN,'-hide_banner','-v','error','-xerror','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
        '-r',str(FPS),'-i','pipe:0','-i',str(AUDIO),'-map','0:v:0','-map','1:a:0','-vf',
        'scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709','-c:v','libx264','-preset','fast',
        '-threads',str(a.threads),'-crf','14','-g','75','-profile:v','high','-level:v','4.1',
        '-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv',
        '-pix_fmt','yuv420p','-c:a','aac','-b:a','256k','-ar','48000','-ac','2','-t','29.60','-movflags','+faststart',
        '-metadata','title=ASTERIA / AFTER TWELVE YEARS','-metadata','comment=Unitree G1 | P208 Balance / P213 servo reference + contact feedback | MuJoCo and Blender',str(path)]
def proof(path,ref):
    # Decode the full video, compare the order and content of every frame to a
    # pre-encode thumbnail. FFmpeg scale also independently checks color metadata.
    pr=subprocess.run([BIN,'-hide_banner','-nostdin','-i',str(path)],capture_output=True)
    info=pr.stderr.decode('utf8','replace')
    for v in ('Duration: 00:00:29.60','Video: h264','yuv420p','1920x1080','25 fps','Audio: aac','48000 Hz','stereo'):
        if v not in info:raise ValueError((v,info))
    cmd=[BIN,'-v','error','-xerror','-nostdin','-threads','3','-i',str(path)]
    raw=subprocess.check_output(cmd+['-map','0:v:0','-an','-vf','scale=160:90:flags=area:in_color_matrix=bt709:out_range=full','-fps_mode','passthrough',
        '-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    fra=np.frombuffer(raw,np.uint8).reshape(-1,90,160,3)
    assert fra.shape==ref.shape==(N,90,160,3),fra.shape
    mae=np.mean(abs(fra.astype('int16')-ref),axis=(1,2,3))
    assert mae.max()<4.,(float(mae.max()),int(mae.argmax()))
    black=fra[:,:,:,:].max(axis=(1,2,3))<8
    assert not np.any(black[:730]),np.flatnonzero(black)
    upper=int(fra[:,:10].max());lower=int(fra[:,-10:].max())
    assert max(upper,lower)<=6,(upper,lower)
    aud=subprocess.check_output(cmd+['-map','0:a:0','-vn','-f','f32le','-acodec','pcm_f32le','pipe:1'])
    arr=np.frombuffer(aud,'<f4').reshape(-1,2)
    assert 1420800<=len(arr)<1420800+1024,len(arr)
    assert np.isfinite(arr).all() and .12<np.max(np.abs(arr))<1.0
    assert np.std(arr[-12000:])<.0035
    diff=np.diff(fra[:739,12:78].astype(np.int16),axis=0)
    return dict(frames=len(fra),width=1920,height=1080,aperture=[W,H],seconds=29.6,fps=25,
        codec='H.264 High, yuv420p BT.709',decoded_audio='AAC stereo 48000 Hz',audio_samples=int(len(arr)),
        audio_peak_dbfs=round(20*math.log10(float(abs(arr).max())),3),
        audio_tail_rms=float(np.std(arr[-12000:])),encode_thumbnail_mae=float(mae.mean()),
        worst_thumbnail_mae=float(mae.max()),worst_frame=int(np.argmax(mae)),
        decoded_matte_max=max(upper,lower),dark_indices=np.flatnonzero(black).tolist(),
        identical_thumbnails=np.flatnonzero(np.max(abs(diff),axis=(1,2,3))==0).tolist(),
        sha256=sha(path),mattes_px=TOP,wipe_x={str(i):round(W*wipe(i)) for i in range(433,506)})
def run(a):
    ps(a,range(N))
    if not AUDIO.is_file():raise OSError('Run foley.py first')
    target=FILM.with_name('AfterTwelveYears.staging.mp4')
    ref=[];t=time.perf_counter()
    child=subprocess.Popen(encoder(target,a),stdin=subprocess.PIPE)
    try:
        for f in range(N):
            frame=render(f,a)
            if f in (38,130,218,302,359,396,418,442,471,497,517,539,563,580,622,641,704):
                frame.save(HERE/('title.png' if f==704 else f'still_{f:03d}.jpg'),quality=96,subsampling=0)
            if f==a.cover:frame.crop((0,TOP,W,TOP+H)).save(HERE/'cover.png')
            child.stdin.write(frame.tobytes())
            ref.append(np.asarray(frame.resize((160,90),Image.Resampling.BOX)))
            if f%75==74:print('Frame',f+1,'encoded',round(time.perf_counter()-t,2),'s',flush=True)
    finally:
        child.stdin.close()
        code=child.wait()
    assert code==0,code
    ref=np.array(ref,dtype=np.uint8)
    # Retain the failed encode and its comparison data if a late QC assertion fires.
    np.savez_compressed(HERE/'AfterTwelveYears.staging.npz',rgb=ref)
    report=proof(target,ref)
    report.update(audio_file_sha256=sha(AUDIO),optics_sha256=sha(HERE/'optics.json'),cover=a.cover,
        first_lit_frame=lit,power_time=trig,trace=sha(HERE/'take.npz'),bytes=target.stat().st_size,encode_time_s=round(time.perf_counter()-t,3))
    target.replace(FILM)
    (HERE/'AfterTwelveYears.staging.npz').replace(REF)
    write(QA,report)
    print('Verified',report['frames'],'frames, 29.60 seconds, AAC stereo',FILM,report['sha256'],flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--frames',type=Path,default=ROOT/'plates')
    p.add_argument('--raw',type=Path,default=ROOT/'raw')
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--cover',type=int,default=711)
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
        assert ma['audio_file_sha256']==sha(AUDIO) and ma['optics_sha256']==sha(HERE/'optics.json')
        print('Verified',report['frames'],report['seconds'],report['codec'],report['decoded_audio'],report['audio_peak_dbfs'],report['sha256'])
    elif a.sample:
        path=HERE/'preview'
        path.mkdir(exist_ok=True)
        for f in a.sample:reel(f,a).save(path/f'{f:04d}.png')
    else:run(a)
if __name__=='__main__':main()
