"""Nonmusical Foley for LAST SHIFT. All onset times are source contacts or documented picture cues."""
from pathlib import Path
import hashlib,json,math,subprocess,wave,re,sys,time
import numpy as np
import imageio_ffmpeg as ff
from audit114 import source_inputs
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'source'
TAKES=SOURCE/'takes.npz'
CONTACTS=SOURCE/'steps.json'
CAMERA=HERE.parent/'shot/camera.json'
WAV=HERE/'LastShift.wav'
RATE=48000
DURATION=28
N=RATE*DURATION
T=np.arange(N,dtype=float)/RATE
RNG=np.random.default_rng(208711409)
TAU=2*np.pi
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def db(x):return 20*math.log10(max(1.e-10,float(x)))
def unit(y):return y/max(1.e-10,np.std(y))
def smooth(t):
    s=np.clip(t,0.,1.)
    return s*s*(3-2*s)
def door(t,a,b,r=.25,tail=.35):return smooth((t-a)/r)*smooth((b-t)/tail)
def band(n,low,high,order=3):
    # The noise is filtered as a continuous realization before applying its envelope.
    size=1<<max(10,(n-1).bit_length())
    z=RNG.standard_normal(size//2+1)+1j*RNG.standard_normal(size//2+1)
    f=np.maximum(.1,np.fft.rfftfreq(size,1/RATE))
    width=1/np.sqrt((1+(low/f)**(2*order))*(1+(f/high)**(2*order)))
    z*=width;z[0]=0.
    return unit(np.fft.irfft(z,size)[:n])
def swell(t,center,width):return np.exp(-.5*((t-center)/width)**2)
def place(bus,start,y,pan=0.,gain=1.):
    i=int(round(start*RATE));end=min(len(bus),i+len(y))
    if i<0 or i>=end:return
    p=np.clip(pan,-1.,1.)
    if np.ndim(p):p=p[:end-i]
    bus[i:end,0]+=y[:end-i]*gain*np.sqrt(.5*(1-p))
    bus[i:end,1]+=y[:end-i]*gain*np.sqrt(.5*(1+p))
def impact(duration,startfreq,thickness,metal,air):
    # Inharmonic shell modes converge to different resonances per impact.
    n=round(duration*RATE);t=np.arange(n)/RATE
    plate=np.zeros(n)
    for hz,tau,amt in metal:
        ph=RNG.uniform(-np.pi,np.pi)
        f=hz*RNG.normal(1,.018)
        phase=TAU*f*(t+.00048*(1-np.exp(-75*t)))+ph
        plate+=amt*np.sin(phase)*np.exp(-t/(tau*RNG.uniform(.88,1.1)))
    r=startfreq*RNG.normal(1,.037)
    pulse=np.sin(TAU*(r*t+1.42*(1-np.exp(-46*t))))*np.exp(-t/thickness)
    hiss=0.
    for lo,hi,tau,amp in air:hiss+=amp*band(n,lo,hi)*np.exp(-t/tau)
    mix=(pulse+plate+hiss)*smooth(t/.0012)*smooth((duration-t)/.024)
    return mix
def slam(near,side,strong,load,step):
    m=(.94 if side==0 else 1.069)*RNG.uniform(.953,1.047)
    key=np.clip((load-175.)/345.,0.,1.)
    # Side-dependent chassis tick, footpad compression and short metal plate decay.
    plate=impact(.45,(92-15*key)*m,.024+.016*key,
        [(191*m,.044,.22),(357*m,.063,.16),(771*m,.045,.17),(1734*m,.029,.12),(2521*m,.029,.067),(3784*m,.026,.052)],
        [(670,7200,.0088,(.28+.195*key)*near),(113,610,.028,.47),(1400,4600,.022,.082)])
    n=len(plate);t=np.arange(n)/RATE
    x=RNG.uniform(.013,.041)
    subtick=(band(n,2200,10400)*.18*near+band(n,433,1040)*.165)*swell(t,x,.0024)
    scuff=band(n,1070,6100)*.041*near*swell(t,.046,.016)
    ring=band(n,1580*m,1830*m,12)*.067*near*swell(t,.015,.014)
    release=band(n,3380,8300)*(.025 if step<175 else .009)*near*swell(t,x+.029,.024)
    out=(plate+subtick+scuff+ring+release)*(1+.16*strong)
    return out
def hall_ir(ear,section):
    # An onset-free direct path is supplied by the dry bus.
    dur,early,out=[(2.42,.031,1.),(2.95,.044,1.06),(4.2,.066,1.22)][section]
    n=round(dur*RATE);t=np.arange(n)/RATE
    ir=np.zeros(n)
    for i,(delay,weight) in enumerate(((1,.155),(1.67,-.137),(2.43,.124),(3.64,.094),(4.07,-.086),(6.32,.064),(8.55,.055))):
        j=round((early*delay+RNG.uniform(-.003,.003))*RATE)
        ir[j]=out*weight*(1+.22*(-1)**(i+ear))
    for lo,hi,t60,level in [(70,580,.81,.28),(437,2670,.56,.175),(2210,7600,.32,.061)]:
        a=band(n,lo,hi)*smooth((t-early)/.068)*np.exp(-(t-early)*(6.91/(dur*t60)))
        ir+=a*(level*out/max(.01,np.linalg.norm(a)))
    return ir
def convolve(x,y):
    size=1<<(len(x)+len(y)-2).bit_length()
    return np.fft.irfft(np.fft.rfft(x,size)*np.fft.rfft(y,size),size)[:len(x)]
def reverb(bus,out):
    for section,(a,b) in enumerate(((0,7),(7,19),(19,26))):
        first,last=round(a*RATE),min(round((b+4.3)*RATE),N)
        sound=bus[first:last].copy()
        sound[int((b-a)*RATE):]=0.
        for ear in (0,1):
            x=sound[:,ear]*.78+sound[:,1-ear]*.22
            out[first:last,ear]+=convolve(x,hall_ir(ear,section))
def perspective(fr,pt):
    eye=np.asarray(fr['eye']);D=np.asarray(fr['look'])-eye;D/=np.linalg.norm(D)
    R=np.cross(D,fr['up']);R/=np.linalg.norm(R)
    delta=pt-eye
    width=2*(delta@D)*math.tan(math.radians(fr['vfov'])/2)*1920/804
    return float(np.clip(2*(delta@R)/max(width,.1),-.78,.78)),float(np.linalg.norm(delta))
def make(data,steps,frames,pulses):
    bus=np.zeros((N,2));master=np.zeros_like(bus)
    # Hull-borne vibration on the exterior, then an interior ventilation floor.
    ext=door(T,.0,3.56,.48,.83)
    early=ext*(.48+.77*swell(T,1.94,.79))
    interior=door(T,2.47,20.35,.85,1.74)
    civic=door(T,18.22,26.57,1.32,3.45)
    hull=band(N,22,48,5)*.018+band(N,55,81,6)*.0048+band(N,100,161,4)*.0022
    ventilation=band(N,56,114,4)*.0065+band(N,142,371)*.0021
    # No calibrated vacuum sound is implied. All ambience is synthetic.
    for ear in (0,1):
        gust=.54+.16*np.cos(T*2.2+ear*.5)+.11*np.cos(T*6.4+ear*.5)
        y=early*(hull+band(N,75,221)*.0034+band(N,382,1001)*.00081)
        y+=interior*(ventilation+gust*(.0076*band(N,168,590)+.0017*band(N,1198,3290))+.00094*band(N,3820,6310))
        y+=civic*(.87*hull+.0033*band(N,88,370)+.0015*band(N,400,1400))
        y+=swell(T,19.62,1.02)*(.010*band(N,33,69,5)+.0023*band(N,334,925))
        master[:,ear]=y
    # Distant structural load transfer. None imply tool use by the G1.
    details=[]
    for t,power,pan in [(2.555,.17,-.35),(6.84,.076,.58),(10.61,.060,-.65),(19.03,.115,.21),(22.73,.049,-.64)]:
        y=impact(1.83,38,.158,[(62,.27,.55),(128,.12,.21),(311,.235,.117),(572,.142,.098),(1219,.116,.028)],
                 [(41,135,.139,.33),(385,701,.042,.095)])
        y=np.convolve(y,np.ones(41)/41,mode='same')
        place(bus,t,y,pan,power)
        details.append(dict(kind='scenic structure',time=t,pan=pan))
    # Compression transients tied to the actual simulator force application.
    pushes=np.linalg.norm(data['push'],axis=1)
    for when in pulses:
        y=impact(.955,51,.087,[(171,.094,.21),(488,.047,.14),(1088,.038,.045)],[(31,202,.097,.28),(311,1030,.042,.145)])
        place(bus,when,y,.035,.193)
        details.append(dict(kind='inertial pulse',frame=float(when*25),time=float(when)))
    # Two opposing airy sweeps, always travelling in the same direction as the optical edge.
    for n,t in enumerate((12.,16.4)):
        size=round(.80*RATE);k=np.arange(size)/size
        pan=(1.-2.*smooth(k))*(1 if n==0 else -1)
        s=(.019*band(size,650,1680)*swell(k,.45,.27)+.015*band(size,2030,7630)*swell(k,.65,.139)+.020*band(size,121,314)*swell(k,.52,.23))*np.sin(np.pi*k)**1.4
        place(master,t,s,.85*pan,.65)
        details.append(dict(kind='wipe',time=t,direction='right to left' if n==0 else 'left to right'))
    # Actual actuator speeds control signal power and spectral envelope.
    for start,end,level in [(75,175,1.2),(175,275,1.),(275,475,1.),(475,650,.72)]:
        clock=np.arange((end-start)*RATE//25)/RATE
        time=clock+start/25
        u=data['qvel'][start:end,6:]
        def env(x):return np.interp(clock,np.arange(len(x))/25,x)
        roots=data['qpos'][start:end,:3]
        dots=np.array([perspective(frames[start+i],q) for i,q in enumerate(roots)])
        pan=env(dots[:,0])*.72
        detail=np.clip(3.55/np.maximum(env(dots[:,1]),.8),.19,1.28)
        win=door(clock,0.,(end-start)/25,.060,.090)
        for side in (0,1):
            knee=u[:,6*side:6*side+6]
            hand=u[:,15+7*side:22+7*side]
            speed=np.sqrt(np.mean(knee**2,axis=1))+.8*np.sqrt(np.mean(hand**2,axis=1))
            a=env(np.tanh(speed*.95))
            # Short, noisy motor brush friction. No scale, beat, or tonal sequence.
            fine=band(len(clock),1830,5800)
            coarse=band(len(clock),463,1005)
            q=band(len(clock),1160,1530,12)
            tooth=band(len(clock),1550,1660,25)
            brush=band(len(clock),415,480,16)
            air=.0035*fine+.006*coarse+.0036*q+.0075*tooth*a+.0065*brush*(1-a)
            y=air*a*(.45+.55*a)*win*level*detail
            place(bus,start/25,y,pan+(.09 if side else -.09))
    landings=[]
    for row in steps:
        f=float(row['frame']);t=f/25.;k=int(round(f));side=int(row['side'])
        assert 75<=f<650 and side in (0,1)
        peak=float(row.get('load',340.))
        pan,d=perspective(frames[k],data['feet'][k,side])
        direct=np.clip((3.16/d)**.76,.16,1.19)
        near=np.clip(3.6/d,.33,1.)
        strong=np.max(pushes[max(0,k-13):k+1])>1.e-5
        power=.130*direct*np.clip((max(40.,peak)/346.)**.51,.62,1.59)
        y=slam(near,side,strong,peak,f)
        if f>=475:
            y=np.convolve(y,np.ones(8)/8,mode='same')
            power*=.80
        place(bus,t,y,pan*.76,power)
        landings.append(dict(frame=f,side=side,load_N=peak,seconds=t,sample=round(t*RATE),
          pan=round(pan*.76,4),distance_m=round(d,3),amplitude=float(power),recent_impulse=bool(strong)))
    reverb(bus,master)
    master+=bus
    master*=smooth((26.91-T)/2.5)[:,None]
    # Prevent DC offsets in the reverberation and protect true peak on AAC.
    master-=master[:round(25*RATE)].mean(axis=0)*smooth(T/.2)[:,None]*smooth((26.91-T)/3.)[:,None]
    srcpeak=float(abs(master).max())
    master*=.708/max(srcpeak,1.e-4)
    return master,landings,details
def levels(path):
    out=subprocess.run([ff.get_ffmpeg_exe(),'-hide_banner','-nostdin','-i',str(path),'-vn','-af','ebur128=peak=true','-f','null','-'],capture_output=True,check=True)
    s=out.stderr.decode('utf8','replace').rsplit('Summary:',1)[-1]
    return dict(lufs=float(re.search(r'I:\s+(-?\d+\.?\d*) LUFS',s).group(1)),peak_db=float(re.search(r'Peak:\s+(-?\d+\.?\d*) dBFS',s).group(1)))
def main():
    if '--check' in sys.argv:
        spec=json.loads((HERE/'events.json').read_text('utf8'))
        for name,path in [('wav',WAV),('controls',TAKES),('contacts',CONTACTS),('camera',CAMERA)]:
            assert spec['sha256'][name]==sha(path),name
        rows=json.loads(CONTACTS.read_text('utf8'))
        assert len(rows)==len(spec['landings'])
        for src,out in zip(rows,spec['landings']):
            assert (round(src['frame']*RATE/25),src['side'])==(out['sample'],out['side'])
        print('Verified',len(rows),'sample-accurate foot contacts',levels(WAV))
        return
    preview='--preview' in sys.argv
    takes=TAKES if not preview else HERE.parent/'shot/independent.npz'
    outdir=HERE/'preview' if preview else HERE
    outdir.mkdir(exist_ok=True)
    dest=outdir/WAV.name
    frames=json.loads(CAMERA.read_text('utf8'))['frames']
    with np.load(takes,allow_pickle=False) as z:
        data={k:z[k] for k in ('qvel','qpos','feet','push')}
    original,pulses,origin,clock=source_inputs(data)
    steps=original if preview else json.loads(CONTACTS.read_text('utf8'))
    assert len(steps)==len(original)
    for src,event in zip(original,steps):
        assert src['frame']==event['frame'] and src['side']==event['side'] and abs(src['load']-event['load'])<1.e-4,(src,event)
    audio,landings,details=make(data,steps,frames,pulses)
    assert len(audio)==N and audio.shape[1]==2 and np.isfinite(audio).all()
    assert np.max(np.abs(audio[-RATE:]))<.0001
    pcm=np.rint(audio*32767).astype('<i2')
    with wave.open(str(dest),'wb') as stream:
        stream.setnchannels(2);stream.setsampwidth(2);stream.setframerate(RATE)
        stream.writeframes(pcm.tobytes())
    report=levels(dest)
    print('Foley',len(landings),'steps,',report,flush=True)
    spec=dict(rate=RATE,samples=N,duration=DURATION,channels=2,**report,
       notes='Procedural nonmusical sound design. Contact timing from the logged 50 Hz rollout. All acoustic levels, ambiences, impulse timbres and reverb are illustrative.',
       landings=landings,other=details,rms_per_second_db=[round(db(np.std(audio[i*RATE:(i+1)*RATE])),2) for i in range(28)],
       sha256={'wav':sha(dest),'controls':sha(takes),'contacts':('preview' if preview else sha(CONTACTS)),'camera':sha(CAMERA)})
    (outdir/'events.json').write_text(json.dumps(spec,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
