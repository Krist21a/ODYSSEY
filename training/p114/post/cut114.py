"""Assemble continuous 25 Hz camera plates, real-time physical takes and a stereo Foley master."""
from cards114 import *
from PIL import ImageChops
from functools import lru_cache
from statistics import NormalDist
import json,hashlib,argparse,time,re,subprocess,os,sys,math
import imageio_ffmpeg as ff
BIN=ff.get_ffmpeg_exe()
FPS=25;N=700
ROOT=HERE.parent
FILM=HERE/'ASTERIA_LastShift.mp4'
AUDIO=HERE/'LastShift.wav'
QA=HERE/'master.json'
REF=HERE/'reference.npz'
FIT=(W,H)
RES=Image.Resampling.LANCZOS
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def framepath(base,f):
    for suffix in ('.png','.jpg','.jpeg','.webp'):
        path=base/f'{f:04d}{suffix}'
        if path.is_file():return path
    raise FileNotFoundError(base/f'{f:04d}.png')
def read(path):
    with Image.open(path) as im:pic=im.convert('RGB')
    if pic.size==(W,1080):
        # Only allow this exception for plates that already contain physical mattes.
        if pic.crop((0,0,W,TOP-1)).getbbox() or pic.crop((0,TOP+H+1,W,1080)).getbbox():
            raise ValueError('Unmatted 16:9 plate would crop the physical subject. '+str(path))
        pic=pic.crop((0,TOP,W,TOP+H))
    if pic.size!=FIT:
        if abs(pic.height-pic.width*H/W)>1.25:raise ValueError((path,pic.size,FIT))
        pic=pic.resize(FIT,RES)
    return pic
def key(f):
    return ('station' if f<75 else 'hall' if f<175 else 'corridor' if f<275 else 'recovery' if f<475 else 'city')
@lru_cache(maxsize=20)
def grades(name):
    source=json.loads((HERE/'grade.json').read_text('utf8'))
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
    lut,glow,noise,c=grades(key(f))
    pic=im.point(lut) if lut else im
    if c['bloom']:
        # A soft-knee, per-channel optical halo. Preserve highlights and blacks.
        src=pic.reduce(3).point(glow*3)
        soft=Image.blend(src.filter(ImageFilter.GaussianBlur(2.25)),src.filter(ImageFilter.GaussianBlur(8.0)),.42)
        pic=ImageChops.screen(pic,soft.resize(FIT,Image.Resampling.BILINEAR))
    if c['grain']:
        # Deterministic Gaussian quantiles. Monochrome grain on the photographed plate only.
        rng=np.random.default_rng(1147001+f)
        n=Image.fromarray(noise[rng.integers(0,256,(H,W),dtype=np.uint8)]).convert('RGB')
        pic=ImageChops.add(pic,n,scale=1.,offset=-128)
    if c['grain'] or c['bloom']:
        pic=Image.composite(pic,im,im.convert('L').point(LUMA))
    return pic
def stamps(f,camera,raw):
    act=plate(f,camera,raw)
    return letterbox(act)
def render(f,a):
    assert 0<=f<N
    p=None;r=None
    if f<650 and not 320<=f<410:
        p=grade(read(framepath(a.frames,f)),f)
    if 300<=f<430:
        r=read(framepath(a.raw,f))
    return stamps(f,p,r)
def ps(a,names):
    # Validate every input in the requested interval before opening the encoder.
    for f in names:
        if f<650 and not 320<=f<410:framepath(a.frames,f)
        if 300<=f<430:framepath(a.raw,f)
def encoder(path,a):
    return [BIN,'-hide_banner','-v','error','-xerror','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
        '-r',str(FPS),'-i','pipe:0','-i',str(AUDIO),'-map','0:v:0','-map','1:a:0','-vf',
        'scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709','-c:v','libx264','-preset','fast',
        '-threads',str(a.threads),'-crf','14','-g','75','-profile:v','high','-level:v','4.1',
        '-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv',
        '-pix_fmt','yuv420p','-c:a','aac','-b:a','256k','-ar','48000','-ac','2','-t','28','-movflags','+faststart',
        '-metadata','title=ASTERIA / THE LAST SHIFT','-metadata','comment=Unitree G1 | P1.13 simulation | ASTERIA P1.14',str(path)]
def proof(path,ref):
    # Decode the full video, compare the order and content of every frame to a
    # pre-encode thumbnail. FFmpeg scale also independently checks color metadata.
    pr=subprocess.run([BIN,'-hide_banner','-nostdin','-i',str(path)],capture_output=True)
    info=pr.stderr.decode('utf8','replace')
    for v in ('Duration: 00:00:28.00','Video: h264','yuv420p','1920x1080','25 fps','Audio: aac','48000 Hz','stereo'):
        if v not in info:raise ValueError((v,info))
    cmd=[BIN,'-v','error','-xerror','-nostdin','-threads','3','-i',str(path)]
    raw=subprocess.check_output(cmd+['-map','0:v:0','-an','-vf','scale=160:90:flags=area:in_color_matrix=bt709:out_range=full','-fps_mode','passthrough',
        '-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    fra=np.frombuffer(raw,np.uint8).reshape(-1,90,160,3)
    assert fra.shape==ref.shape==(N,90,160,3),fra.shape
    mae=np.mean(abs(fra.astype('int16')-ref),axis=(1,2,3))
    assert mae.max()<4.,(float(mae.max()),int(mae.argmax()))
    black=fra[:,:,:,:].max(axis=(1,2,3))<8
    assert not np.any(black[:639]),np.flatnonzero(black)
    upper=int(fra[:,:10].max());lower=int(fra[:,-10:].max())
    assert max(upper,lower)<=6,(upper,lower)
    aud=subprocess.check_output(cmd+['-map','0:a:0','-vn','-f','f32le','-acodec','pcm_f32le','pipe:1'])
    arr=np.frombuffer(aud,'<f4').reshape(-1,2)
    assert 48000*28<=len(arr)<48000*28+1024,len(arr)
    assert np.isfinite(arr).all() and .12<np.max(np.abs(arr))<1.0
    assert np.std(arr[-12000:])<.0035
    diff=np.diff(fra[:650,12:78].astype(np.int16),axis=0)
    return dict(frames=len(fra),width=1920,height=1080,aperture=[W,H],seconds=28,fps=25,
        codec='H.264 High, yuv420p BT.709',decoded_audio='AAC stereo 48000 Hz',audio_samples=int(len(arr)),
        audio_peak_dbfs=round(20*math.log10(float(abs(arr).max())),3),
        audio_tail_rms=float(np.std(arr[-12000:])),encode_thumbnail_mae=float(mae.mean()),
        worst_thumbnail_mae=float(mae.max()),worst_frame=int(np.argmax(mae)),
        decoded_matte_max=max(upper,lower),dark_indices=np.flatnonzero(black).tolist(),
        identical_thumbnails=np.flatnonzero(np.max(abs(diff),axis=(1,2,3))==0).tolist(),
        sha256=sha(path),mattes_px=TOP,wipe_x={str(i):round(W*wipe(i)) for i in range(300,430)})
def run(a):
    ps(a,range(N))
    if not AUDIO.is_file():raise OSError('Run sound114.py first')
    target=FILM.with_name('lastshift.staging.mp4')
    ref=[];t=time.perf_counter()
    child=subprocess.Popen(encoder(target,a),stdin=subprocess.PIPE)
    try:
        for f in range(N):
            frame=render(f,a)
            if f in (38,126,230,310,334,424,509,599,627,674):
                frame.save(HERE/('title.png' if f==674 else f'still_{f:03d}.jpg'),quality=96,subsampling=0)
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
    np.savez_compressed(HERE/'lastshift.staging.npz',rgb=ref)
    report=proof(target,ref)
    report.update(audio_file_sha256=sha(AUDIO),optics_sha256=sha(HERE/'grade.json'),cover=a.cover,
        bytes=target.stat().st_size,encode_time_s=round(time.perf_counter()-t,3))
    target.replace(FILM)
    (HERE/'lastshift.staging.npz').replace(REF)
    write(QA,report)
    print('Verified',report['frames'],'frames, 28 seconds, AAC stereo',FILM,report['sha256'],flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--frames',type=Path,default=ROOT/'shot/frames')
    p.add_argument('--raw',type=Path,default=ROOT/'source/raw')
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--cover',type=int,default=600)
    p.add_argument('--cards',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--sample',nargs='+',type=int)
    a=p.parse_args()
    if a.cards:
        test();letterbox(endtitle()).save(HERE/'title.png')
        flat=Image.new('RGB',FIT,(128,128,128))
        std=float(np.asarray(grade(flat,11))[:,:,0].std())
        assert 1.28<std<1.58
        assert not grade(Image.new('RGB',FIT),42).getbbox()
        print('Film grain sigma',round(std,3))
    elif a.check:
        test()
        with np.load(REF) as z:report=proof(FILM,z['rgb'])
        ma=json.loads(QA.read_text('utf8'))
        assert all(v==ma[k] for k,v in report.items())
        assert ma['audio_file_sha256']==sha(AUDIO) and ma['optics_sha256']==sha(HERE/'grade.json')
        print('Verified',report['frames'],report['seconds'],report['codec'],report['decoded_audio'],report['audio_peak_dbfs'],report['sha256'])
    elif a.sample:
        path=HERE/'preview'
        path.mkdir(exist_ok=True)
        for f in a.sample:render(f,a).save(path/f'view_{f:04d}.png')
    else:run(a)
if __name__=='__main__':main()
