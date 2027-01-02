"""Shared offline film tools. The archived 50 Hz pose is copied only to a display MjData."""
from pathlib import Path
import sys, json, subprocess as sp, hashlib, time
import numpy as np
import mujoco as mj
import imageio_ffmpeg as ff
from PIL import Image, ImageDraw
T=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(T))
from p203.film.make import Stage, View, angle, text, sha, npz, smooth
from p20.arm.audit import within_limits

FPS=25
W,H=1920,1080
BG='#08121b'
FG='#f0f4f7'
SUB='#a3bbca'
LINE='#294253'
DIM='#678399'
GREEN='#71efcd'
AMBER='#ffc27d'
BLUE='#88caff'
PINK='#ff9a9e'
FF=ff.get_ffmpeg_exe()

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n','utf8')

def read(path):return json.loads(path.read_text('utf8'))

class Room(View):
    """Reuse the P203 lighting but bypass its SQLite image cache entirely."""
    studio=Stage.studio
    def __init__(self,a,w,h):
        sc=dict(a['case'])
        sc.setdefault('resistance',1.)
        super().__init__(sc,w,h)
        if not sc['locked'] and 'damping' in sc:
            self.m.dof_damping[-1]=.020*sc['damping']
            self.m.dof_frictionloss[-1]=.006*sc['friction']
        self.m.vis.headlight.ambient[:]=(.44,.48,.53)
        self.m.vis.headlight.diffuse[:]=(.42,.42,.42)
        self.m.vis.headlight.specular[:]=(.18,.18,.19)
        self.m.vis.map.shadowclip=1.7

def trace(p):
    a=npz(p)
    c=json.loads(str(a['scenario']))
    r=json.loads(str(a['result']))
    n=len(a['time'])-1
    assert a['qpos'].shape==(n+1,38) and a['ctrl'].shape==(n+1,29)
    assert np.isfinite(a['qpos']).all()
    np.testing.assert_allclose(a['time'],np.arange(n+1)*.02,rtol=0,atol=1e-8)
    np.testing.assert_allclose(a['time2'],np.arange(n*10+1)*.002,rtol=0,atol=1e-8)
    np.testing.assert_array_equal(a['qpos'][:,36:],a['device2'][::10])
    # All exported physics measurements are endpoint samples. Screen plots use no future data.
    keys=('qpos','qvel','ctrl','contacts2','device2','power2')
    key=hashlib.sha256(b''.join(a[k].tobytes() for k in keys)).hexdigest()
    if r.get('hash'):assert key==r['hash'],p
    assert bool(r['power'])==bool(a['power2'][-1,1])
    a.update(case=c,r=r,cx=smooth(a['qpos'][:,0],12),src=dict(path=p.resolve().relative_to(T).as_posix(),
             sha256=sha(p),state=key,case=c,ticks=n+1,policy=r.get('family')))
    return a

def ease(v):
    u=max(0.,min(1.,v))
    return u*u*(3.-2.*u)

def canvas(title,side,series):
    im=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(im)
    text(d,36,46,'ASTERIA',31,FG,True)
    text(d,211,47,'/   '+series,24,SUB)
    text(d,960,46,title,34,FG,True,anc='mm')
    text(d,1884,48,side,23,SUB,anc='rm')
    d.line((36,91,1884,91),fill=LINE,width=2)
    return im,d

def bottom(d,detail,end):
    d.line((36,1005,1884,1005),fill=LINE,width=2)
    text(d,36,1041,detail,21,SUB)
    text(d,1884,1041,end,21,FG,anc='rm')

def graph(d,x,y,w,h,tracks,limit,colors,j,dt=1):
    """Render only the data up to the current sample, with a common fixed axis."""
    n=len(tracks[0])-1
    for k in (0,.5,1):
        yy=round(y+(1-k)*h)
        d.line((x,yy,x+w,yy),fill=LINE,width=1)
    end=x+round(w*j/n)
    d.line((end,y-3,end,y+h+3),fill=SUB,width=1)
    for c,tr in zip(colors,tracks):
        upto=np.unique(np.r_[np.arange(0,j,dt),j])
        xx=x+np.rint(w*upto/n)
        yy=y+h-np.rint(h*np.maximum(tr[upto],0)/limit)
        if len(xx)>1:d.line(list(zip(xx.tolist(),yy.tolist())),fill=c,width=3,joint='curve')
        cy=int(yy[-1])
        d.ellipse((end-4,cy-4,end+4,cy+4),fill=c)

class Film:
    def __init__(self,path,meta,book=None):
        self.path=path
        self.book=book or path.parent
        self.book.mkdir(exist_ok=True,parents=True)
        path.parent.mkdir(exist_ok=True,parents=True)
        self.work=path.with_name(path.stem+'.working.mp4')
        self.enc=sp.Popen([FF,'-nostdin','-v','error','-y','-f','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r','25',
            '-i','pipe:0','-an','-filter_threads','1','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
            '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-threads','2',
            '-crf','15','-g','50','-preset','veryfast','-movflags','+faststart',str(self.work)],stdin=sp.PIPE)
        self.thumbs=[]
        self.meta=meta
        self.t0=time.monotonic()
    def append(self,im):
        assert im.size==(W,H)
        self.thumbs.append(np.asarray(im.resize((128,72),Image.Resampling.BOX)))
        self.enc.stdin.write(im.tobytes())
        if len(self.thumbs)%100==0:print(self.path.name,len(self.thumbs),'frames',round(time.monotonic()-self.t0,1),'s',flush=True)
    def close(self):
        self.enc.stdin.close()
        assert self.enc.wait()==0
        n=len(self.thumbs)
        assert n==sum(z['frames'] for z in self.meta['shots'])
        stem=self.book/self.path.stem
        np.savez_compressed(stem.with_suffix('.npz'),rgb=np.array(self.thumbs))
        self.meta.update(frames=n,duration=n/FPS,fps=FPS,display='1920x1080 h264 yuv420p bt709',sha256=sha(self.work),
             software={p.relative_to(T).as_posix():sha(p) for p in [Path(__file__),Path(sys.argv[0]).resolve(),
                       T/'p203/film/make.py',T/'p201/film201.py',T/'p116/cabinet.py']},mujoco=mj.__version__)
        save(stem.with_suffix('.json'),self.meta)
        qc=verify(self.work,stem)
        self.work.replace(self.path)
        save(stem.with_suffix('.qc.json'),qc)
        print(self.path.name, n,'frames verified',self.meta['duration'],'s, max MAE',round(qc['max_mae'],3),flush=True)

def verify(movie,stem=None):
    stem=stem or movie.with_suffix('')
    meta=read(stem.with_suffix('.json'))
    assert meta['sha256']==sha(movie)
    for p,k in meta['software'].items():assert sha(T/p)==k,p
    for row in meta['inputs']:
        assert sha(T/row['path'])==row['sha256'],row
    for shot in meta['shots']:
        for i in shot['columns']:
            # Ended recordings are replaced by explicit status cards, never pose holds.
            assert shot['start_tick']<meta['inputs'][i]['ticks']
            if not shot.get('end_cards'):
                assert shot['start_tick']+2*(shot['frames']-1)<meta['inputs'][i]['ticks']
    assert sum(x['frames'] for x in meta['shots'])==meta['frames']
    banner=sp.run([FF,'-hide_banner','-i',str(movie)],capture_output=True).stderr.decode('utf8','ignore')
    for word in ('1920x1080','25 fps','h264','yuv420p','bt709'):assert word in banner,banner
    raw=sp.check_output([FF,'-v','error','-xerror','-threads','2','-i',str(movie),'-an','-filter_threads','1',
        '-vf','scale=128:72:flags=area:in_color_matrix=bt709:out_range=full','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    rgb=np.frombuffer(raw,np.uint8).reshape(-1,72,128,3)
    ref=npz(stem.with_suffix('.npz'))['rgb']
    assert rgb.shape==ref.shape and len(ref)==meta['frames']
    err=np.abs(rgb.astype(np.int16)-ref).mean(axis=(1,2,3))
    assert err.max()<4.,err.max()
    return dict(frames=len(rgb),seconds=meta['duration'],sha256=sha(movie),manifest=sha(stem.with_suffix('.json')),
        mean_mae=float(err.mean()),max_mae=float(err.max()),worst_frame=int(err.argmax()),source_hashes=True)
