"""Continuous 12.8 s cinema-only close cut. Identical 25 Hz action. No simulation wipe."""
from cut import *
from types import SimpleNamespace
import wave
p=argparse.ArgumentParser()
p.add_argument('--frames',type=Path,default=HERE/'plates')
p.add_argument('--wait',type=float,default=0.)
args=p.parse_args()
start=310;end=630
out=HERE/'Switchgear.mp4'
file=HERE/'Switchgear.wav'
with wave.open(str(HERE/'Clean.wav'),'rb') as reader:
    reader.setpos(start*1920);data=np.frombuffer(reader.readframes((end-start)*1920),'<i2').reshape(-1,2).astype(float)
for clip,n in [(data,7600),(data[::-1],20000)]:
    clip[:n]*=np.sin(np.linspace(0,np.pi/2,n))[:,None]**2
with wave.open(str(file),'wb') as f:
    f.setparams((2,2,48000,len(data),'NONE','NONE'));f.writeframes(np.rint(data).astype('<i2').tobytes())
command=encoder(out,SimpleNamespace(threads=4))
command[command.index(str(AUDIO))]=str(file)
command[command.index('29.60')]='12.80'
command[command.index('title=ASTERIA / AFTER TWELVE YEARS')]='title=ASTERIA / SWITCHGEAR'
proc=subprocess.Popen(command,stdin=subprocess.PIPE)
sigs=[]
try:
    for i in range(start,end):
        path=args.frames/f'{i:04d}.png'
        deadline=time.monotonic()+args.wait
        while not path.exists():
            if time.monotonic()>deadline:raise TimeoutError(path)
            time.sleep(.66)
        pic=grade(read(path),i)
        if i in [335,365,393,415,454,484,501,517,535,552,566,608]:pic.save(HERE/f'hero_{i}.jpg',quality=97,subsampling=0)
        alpha=min(smooth((i-start+1)/6),smooth((end-i)/9))
        if alpha<1.:pic=pic.point(lambda x:round(x*alpha))
        img=letterbox(pic)
        proc.stdin.write(img.tobytes())
        sigs.append(np.asarray(img.resize((160,90),Image.Resampling.BOX)))
finally:
    proc.stdin.close();rc=proc.wait()
assert rc==0
cmd=[BIN,'-v','error','-nostdin','-xerror','-threads','3','-i',str(out)]
raw=subprocess.check_output(cmd+['-map','0:v','-an','-vf','scale=160:90:flags=area:in_color_matrix=bt709:out_range=full','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
fra=np.frombuffer(raw,np.uint8).reshape(-1,90,160,3)
assert len(fra)==end-start
err=abs(fra.astype(np.int16)-np.asarray(sigs)).mean((1,2,3))
assert err.max()<4 and not np.any(np.max(np.abs(np.diff(fra.astype(np.int16),axis=0)),axis=(1,2,3))==0)
raw=subprocess.check_output(cmd+['-map','0:a','-vn','-f','f32le','-acodec','pcm_f32le','pipe:1'])
a=np.frombuffer(raw,'<f4').reshape(-1,2)
assert len(data)<=len(a)<len(data)+1024 and np.max(abs(a))<1.0
corr=np.corrcoef(data[:,0],a[:len(data),0])[0,1]
assert corr>.98
report=dict(sha256=sha(out),n=len(fra),seconds=len(fra)/25,range_inclusive=[start,end-1],decoded_peak=float(np.max(abs(a))),source_correlation=corr,max_thumbnail_error=float(err.max()),take=sha(HERE/'take.npz'))
write(HERE/'switchgear.json',report)
print(report)
