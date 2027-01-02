"""FIRST LIGHT. Original procedural mechanical Foley. Control samples are replayed
through MuJoCo at 2 ms to isolate individual foot contact and device impulses.
Use python -B p20/film/foley.py in training, then --check to audit without rewriting.
"""
from pathlib import Path
import numpy as np
import hashlib, json, math, re, subprocess, sys, wave
import mujoco as mj
import imageio_ffmpeg as ff
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from p20.arm.audit import origin
from p116.cabinet import Monitor
WAV=HERE/'firstlight.wav'
SOURCE=HERE/'take.npz'
REPORT=HERE/'sound.json'
SEED=2087200105
RATE=48000
N=RATE*27
T=np.arange(N,dtype=float)/RATE
RNG=np.random.default_rng(SEED)
TAU=2*np.pi
SWEEPS=((293,310),(360,377))
DELAYS=(.80,1.80,2.90,4.10,5.50,6.90,8.20)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf8'))
def first(x):return int(np.flatnonzero(x)[0])
def clocks(k):return dict(tick_2ms=int(k),seconds=k/500.,frame=k/20.,sample=int(k)*96)

def extract():
    spec=read(HERE/'take.json')
    assert digest(SOURCE)==spec['source_sha256']
    with np.load(SOURCE,allow_pickle=False) as z:a=dict(z)
    s=json.loads(str(a['scenario']))
    r=json.loads(str(a['result']))
    assert r['hash']==spec['extended']['hash'] and r['success'] and r['steps']==1250
    assert np.array_equal(a['time2'],np.arange(12501)*.002)
    assert np.array_equal(a['time'],np.arange(1251)*.020)
    m,d,feet,_=origin(s)
    mon=Monitor(m)
    floor=m.geom('floor').id
    side=np.full(m.ngeom,-1,dtype=int)
    side[feet[0]]=0;side[feet[1]]=1
    load=np.zeros((12501,2));held=np.zeros(12501,dtype=int)
    wrench=np.zeros(6)
    for i in range(1,1251):
        d.ctrl[:]=a['ctrl'][i]
        for k in range(10*i-9,10*i+1):
            mj.mj_step(m,d)
            mon.step(d);held[k]=mon.hold
            assert (mon.fd,mon.fl)==tuple(a['contacts2'][k])
            assert (mon.opened,mon.power)==tuple(a['power2'][k])
            for j,(u,v) in enumerate(d.contact.geom):
                b=v if u==floor else u if v==floor else -1
                if b!=-1 and side[b]>=0:
                    mj.mj_contactForce(m,d,j,wrench)
                    load[k,side[b]]+=max(0.,wrench[0])
        mj.mj_fwdPosition(m,d)
        for key,y in [('qpos',d.qpos),('qvel',d.qvel)]:
            assert np.array_equal(a[key][i],y),(i,key)
    # Detect post-swing onset. Reject a simultaneous two-foot reset and edge chatter.
    planted=load>1.
    steps=[]
    for k,j in np.argwhere((~planted[:-1])&planted[1:]):
        k=int(k)+1;j=int(j)
        if k<30 or planted[k-30:k,j].any() or planted[k:k+20,j].mean()<.7:continue
        f=load[k:k+32,j]
        nearest=np.flatnonzero((a['time']>=k*.002-.002)&a['contact'][:,j].any(1))
        if not len(nearest) or a['time'][nearest[0]]>k*.002+.04:continue
        steps.append(dict(**clocks(k),side=j,peak_N=float(f.max()),impulse_64ms_Ns=float(f.sum()*.002),tick_20ms=int(nearest[0])))
    threshold=first(a['device2'][:,1]>=.414)
    ticks=dict(door_contact=first(a['contacts2'][:,0]>.10),
               door_open=first(a['power2'][:,0]),
               lever_contact=first(a['contacts2'][:,1]>.10),
               lever_threshold=threshold,
               lever_stop=first(a['device2'][:,1]>=.545),
               power_on=first(a['power2'][:,1]))
    assert sorted(ticks.values())==list(ticks.values())
    assert ticks['power_on']==first(held>=70)
    assert np.array_equal(held[ticks['power_on']-69:ticks['power_on']+1],np.arange(1,71))
    assert all(abs(ticks[key]*.002-r[key])<1e-7 for key in ('door_contact','lever_contact','door_open','power_on'))
    return a,steps,ticks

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
    for section,(a,b) in enumerate(((0,8),(8,15),(15,27))):
        first,last=round(a*RATE),min(round((b+4.3)*RATE),N)
        sound=bus[first:last].copy()
        sound[int((b-a)*RATE):]=0.
        for ear in (0,1):
            x=sound[:,ear]*.78+sound[:,1-ear]*.22
            out[first:last,ear]+=convolve(x,hall_ir(ear,section))
def levels(path):
    out=subprocess.run([ff.get_ffmpeg_exe(),'-hide_banner','-nostdin','-i',str(path),'-vn','-af','ebur128=peak=true','-f','null','-'],capture_output=True,check=True)
    s=out.stderr.decode('utf8','replace').rsplit('Summary:',1)[-1]
    return dict(lufs=float(re.search(r'I:\s+(-?\d+\.?\d*) LUFS',s).group(1)),peak_db=float(re.search(r'Peak:\s+(-?\d+\.?\d*) dBFS',s).group(1)))

def render(a,steps,ticks):
    # Spatial beds are fictional. Timing of step, plate, detent and power are measured.
    bus=np.zeros((N,2));master=np.zeros_like(bus)
    t={k:v/500 for k,v in ticks.items()}
    on=t['power_on']
    encounter=door(T,7.2,on+1.1,1.65,1.35)
    shelter=door(T,0.,16.8,.34,2.2)*(1.-.58*encounter)
    city=door(T,on+.19,26.3,2.85,3.7)
    # Stagnant, ventilated corridor and a larger space emerging beyond. Independent ears.
    structure=band(N,28,62,5)*.010+band(N,99,245,5)*.0027
    draught=band(N,72,208)*.004+band(N,210,642)*.0017
    for ear in range(2):
        wind=band(N,88,355)*.0035+band(N,362,1190)*.0017+.00054*band(N,1176,6000)
        g=.74+.21*np.sin(1.35*T+.5*ear)+.10*np.cos(T*3.1)
        master[:,ear]=shelter*(.84*structure+.87*draught+wind*g)
        master[:,ear]+=city*(1.45*structure+.44*draught+1.32*wind)
    # Motor brush noise follows the recorded leg, wrist and shoulder speeds. No tonal sequence.
    v=a['qvel']
    for j in range(2):
        for side in range(2):
            if j==0:
                vel=v[:,6+6*side:12+6*side]
                g=1.25;air=(.0015,.0029,.0022,.0053)
            else:
                vel=v[:,21+7*side:28+7*side]
                g=1.45;air=(.0027,.0036,.0027,.0065)
            env=np.tanh(g*np.linalg.norm(vel,axis=1)/math.sqrt(vel.shape[1]))
            var=np.interp(T,a['time'],env)*door(T,.16,19.,.35,1.05)
            grain=air[0]*band(N,1280,5800)+air[1]*band(N,385,890)+air[2]*band(N,1210,1430,16)
            gear=air[3]*(var*band(N,1720,1890,20)+(1.-var)*band(N,530,667,13))
            # Narrow-band servo pass, frequency follows measured velocity, mixed below the chassis noise.
            tooth=TAU*np.cumsum((273+42*j+19*side)+var*(316+48*j)+9*band(N,11,45))/RATE
            motor=(.0031+.0015*j)*(np.sin(tooth)+.55*np.sin(2.07*tooth)+.2*np.sin(3.01*tooth))
            r=var*(.54+.46*var)*(.85+.48*encounter)*(grain+gear+motor)
            place(bus,0.,r,(side-.5)*.32)
    # Weight and contact energy from each true contact, independent of editorial timing.
    for i,e in enumerate(steps):
        sec=e['seconds']
        k=e['side']
        span=e['impulse_64ms_Ns']
        level=.102*np.clip((e['peak_N']/365)**.23*(span/14.)**.49,.4,1.37)*(.86+.21*smooth(sec/4.))
        pan=round(float((k-.5)*.13-.18+.36*smooth(sec/7)),3)
        step=slam(1.,k,False,e['peak_N'],sec*25)
        place(bus,sec,step,pan,level)
        # Footpad damper, only after a loaded touchdown.
        weight=impact(.55,49,.053,[(118,.055,.3),(259,.066,.14)],[(55,135,.032,.28)])
        place(bus,sec+.008,weight,.5*pan,level*.39)
        e.update(pan=pan,gain=round(float(level),6))
    events=[]
    def hit(kind,clip,gain,pan,delay=0.):
        sec=t[kind]+delay
        place(bus,sec,clip,pan,gain)
        events.append(dict(kind=kind,**clocks(ticks[kind]),delay_s=delay,amplitude=gain))
    # The first layer is palm against a hollow cover. The hinge and latch are distinct.
    hit('door_contact',impact(.68,130,.026,[(271,.048,.37),(682,.034,.16),(1560,.034,.12),(2920,.019,.08)],
                             [(222,1100,.021,.57),(1640,7220,.011,.38)]),.185,.12)
    hit('door_open',impact(.45,177,.017,[(478,.031,.20),(1027,.019,.35),(2420,.025,.21),(5611,.011,.24)],
                           [(610,3270,.012,.55),(2820,12610,.006,.47)]),.109,.17)
    hit('lever_contact',impact(.51,160,.024,[(397,.029,.39),(1164,.029,.37),(2803,.017,.22),(5320,.011,.13)],
                               [(325,960,.016,.51),(976,8170,.011,.55)]),.157,.125)
    # Small toggle spring near centre of travel. Avoid a fictitious click at the angle threshold.
    hit('lever_stop',impact(.53,103,.018,[(246,.041,.32),(543,.022,.55),(1831,.031,.37),(3974,.017,.2)],
                             [(715,3841,.012,.39),(2580,9660,.008,.48)]),.166,.15)
    # Contact rub is modulated independently by hinge speed and hand pressure.
    for j,key in enumerate(('door_contact','lever_contact')):
        start=t[key];a0=round(start*500);a1=a0+(711 if j==0 else 409)
        span=(a1-a0)*96
        time=np.arange(span)/RATE
        angle=a['device2'][a0:a1,j]
        speed=np.abs(np.gradient(angle)*500)
        normal=a['contacts2'][a0:a1,j]
        contact=np.sqrt(np.convolve(normal/3.5,np.ones(17)/17,mode='same'))
        z=np.interp(time,np.arange(len(speed))/500,np.minimum(speed,1.65))*.47
        pressure=np.interp(time,np.arange(len(speed))/500,contact)
        env=door(time,0.,span/RATE,.021,.053)
        hinge=band(span,514+100*j,718+100*j,12)*.012+band(span,1270,4170)*.0056
        rattle=band(span,218,491)*.028+band(span,1156,1355,20)*.014+band(span,3790,9900)*.0061
        flex=np.sin(TAU*np.cumsum(142+55*j+54*z+10*band(span,4,19))/RATE)*.008
        place(bus,start,env*((hinge+flex)*z+pressure*rattle),.13)
    # A switchboard contactor energizes only after crossing and the uninterrupted hold.
    relay=impact(.67,101,.033,[(288,.037,.36),(561,.04,.32),(940,.021,.22),(2561,.019,.16),(4764,.022,.12)],
                 [(156,1090,.022,.45),(1720,14200,.013,.51)])
    hit('power_on',relay,.213,.145)
    place(bus,on+.029,impact(.45,125,.024,[(816,.025,.22),(3400,.015,.12)],
                            [(710,9800,.007,.52),(1960,4700,.01,.18)]),.12,.125)
    # Resonant structural transmission follows the energization. No transformer sound precedes it.
    x=T-on
    assert abs(on-ticks['power_on']*.002)<1.e-10
    start_gate=smooth(x/.035)
    surge=start_gate*np.exp(-np.maximum(0.,x)/1.15)
    steady=start_gate*smooth(x/.54)*smooth((26.16-T)/3.25)
    mains_phase=TAU*50.*T+.008*np.sin(TAU*1.15*T)
    excitation=.0067*np.sin(mains_phase)+.0126*np.sin(2.*mains_phase+.6)+.0038*np.sin(4.*mains_phase)
    smear=band(N,27,70,6)*.0093+.0047*band(N,82,129,8)+.0019*band(N,163,329)
    winding=band(N,448,1050)*.0018+band(N,1220,3180)*.00095
    surge0=.029*band(N,26,83,6)+.008*band(N,116,359)+.003*band(N,277,1798)
    for ear in (0,1):
        master[:,ear]+=((1.-.37*smooth((x-2.7)/4.))*excitation+smear+winding)*steady
        master[:,ear]+=surge*(surge0+.014*band(N,36,106)*swell(x,.16,.24))
        master[:,ear]+=steady*band(N,59,156)*.0045
    # Secondary distribution gates follow the agreed optical cue offsets in the city.
    for j,delay in enumerate(DELAYS):
        sec=on+delay
        pan=[.18,-.4,.39,-.59,.49,-.76,.73][j]
        amount=.087*math.exp(-j*.132)
        impulse=impact(2.08,47,.143,[(71,.199,.47),(182,.148,.21),(360,.188,.14),(731,.17,.084),(1141,.104,.041)],
                       [(31,114,.12,.39),(222,761,.048,.21),(620,2180,.032,.109)])
        width=4+5*j
        impulse=np.convolve(impulse,np.ones(width)/width,'same')
        place(bus,sec,impulse,pan,amount)
        warm=band(48000,108,363)*.013+band(48000,91,158,7)*.020+band(48000,496,1150,7)*.0044
        place(master,sec,warm*door(np.arange(RATE)/RATE,0.,1.,.16,.84),pan,.51*math.exp(-.12*j))
        events.append(dict(kind='scenic_grid',zone=j+1,delay_s=delay,seconds=round(sec,6),sample=round(sec*RATE)))
    # Wipe motion is restrained, with the return dipped below the relay release.
    for i,(a0,b0) in enumerate(SWEEPS):
        sec=a0/25
        n=(b0-a0+1)*1920;q=np.arange(n)/n
        p=(1-2*(.38*q+.62*smooth(q)))*(.81 if not i else -.81)
        y=(.013*band(n,380,1300)*swell(q,.42,.28)+.009*band(n,2030,7600)*swell(q,.63,.19)+.014*band(n,134,242)*swell(q,.53,.24))*np.sin(np.pi*q)**1.5
        place(master,sec,y,p,.87 if not i else .55)
        events.append(dict(kind='wipe',frames=[a0,b0],seconds=sec,sample=a0*1920,direction='left to right' if i else 'right to left'))
    reverb(bus,master)
    master+=bus
    # No time-stretching, pre-echo, dither or audio limiter latency.
    master-=master.mean(axis=0)
    master*=smooth(T/.16)[:,None]*smooth((25.94-T)/2.75)[:,None]
    peak=np.abs(master).max()
    master=np.tanh(master*(1.92/peak))
    master*=.719/np.max(np.abs(master))
    return master,events

def main():
    a,steps,ticks=extract()
    if '--check' in sys.argv:
        spec=read(REPORT)
        assert spec['wav_sha256']==digest(WAV)
        assert spec['take_sha256']==digest(SOURCE)
        assert spec['ticks_2ms']==ticks
        assert [(p['sample'],p['side']) for p in steps]==[(p['sample'],p['side']) for p in spec['landings']]
        for event in spec['events']:
            assert abs(event['seconds']*RATE-event['sample'])<1.e-6
        with wave.open(str(WAV),'rb') as f:
            assert (f.getnframes(),f.getnchannels(),f.getframerate(),f.getsampwidth())==(N,2,RATE,2)
            pcm=np.frombuffer(f.readframes(N),'<i2').reshape(N,2)
        assert not pcm[-RATE:].any()
        assert np.max(abs(pcm))<29000 and np.std(pcm[:,1].astype(float)-pcm[:,0])>16
        assert levels(WAV)==spec['levels']
        print('Verified 12500 physical steps,',len(steps),'footfalls,',spec['levels'],spec['wav_sha256'])
        return
    x,events=render(a,steps,ticks)
    assert x.shape==(N,2) and np.isfinite(x).all()
    with wave.open(str(WAV),'wb') as f:
        f.setparams((2,2,RATE,N,'NONE','NONE'));f.writeframes(np.rint(32767*x).astype('<i2').tobytes())
    metrics=levels(WAV)
    report=dict(title='ASTERIA / FIRST LIGHT',rate=RATE,samples=N,duration=N/RATE,channels=2,bits=16,
        levels=metrics,seed=SEED,source='take.npz',take_sha256=digest(SOURCE),wav_sha256=digest(WAV),
        ticks_2ms=ticks,landings=steps,events=events,device={name:clocks(k) for name,k in ticks.items()},
        notes='All sound is procedural. Initial hand hits use the first measured normal force >0.1 N. Monitor event names refer to later confirmation. The 70-step hold starts after the lever settles. The seven delayed light and power responses are scene design. Feet use 2 ms MuJoCo actuator replay, requiring the preceding 60 ms to be unloaded and at least 14 support samples in the next 40 ms.',
        rms_per_sec_dbfs=[round(db(np.std(x[i*RATE:(i+1)*RATE])),3) for i in range(27)])
    REPORT.write_text(json.dumps(report,allow_nan=False,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(len(steps),'foot contacts',ticks,metrics,'RMS',report['rms_per_sec_dbfs'],flush=True)
if __name__=='__main__':main()
