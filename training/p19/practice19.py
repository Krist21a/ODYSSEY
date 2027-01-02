"""Development sequences and continuous objective for contact-aware transfer."""
from motion19 import *
from stride19 import HUMAN
def cases(rng,it,count,valid=False,stage='stride'):
    mixed=stage=='paired'
    batch=[]
    for i in range(count):
        k=(i if valid else it*3+i*5)%14
        base=(3470000 if valid else 3410000) if mixed else (3390000 if valid else 3310000)
        seed=base+int(rng.integers(9700))
        n=int(rng.integers(173,213) if valid else rng.integers(132,166))
        v=float(rng.uniform(.17,.254));turn=float(rng.uniform(.16,.237))*(1 if k%2 else -1)
        if k==6:v=.296
        w=turn if k in (1,3,4,5,7,11,13) else 0.
        parts=[(n,v,w)]
        pulses=[]
        if k in (2,8,10):parts=[(n//2+6,.176,w),(n//2+7,.29 if k!=8 else v,turn if k==10 else 0.)]
        if k in (4,9,13) and (mixed or it>=6):
            parts=[(n//2+17,v,w),(70,0.,0.),(n//2+14,v*.93,-turn)]
        if k in (5,11,12) and it>5:pulses=[(int(rng.integers(71,108)),float(rng.uniform(3.45,6.41)),float(rng.uniform(-168.,168.)))]
        if mixed and k%4!=0:parts.append((67,.202,-turn))
        s=motion(seed,parts,pulses,float(rng.uniform(.405,.814)),25,98 if valid else 79)
        cues=[]
        if k in (3,7,9,10,13) or mixed and k not in (0,6,12):
            a=int(rng.integers(30,49));end=s['b']+int(rng.integers(-16,20))
            for code in rng.permutation(np.arange(1,8)):
                b=min(end,a+int(rng.integers(48 if k%3==0 else 64,94)))
                if b<a+16:break
                cues.append([a,b,int(code)]);a=b
        s['cues']=cues;batch.append(s)
    return batch
def objective(r,stage='stride'):
    m=summarize(r);miss=.01*m['error_cm']
    if r.fall or r.n<60:return -8.+5.*r.n/r.s['n'],miss
    if m['landings']<3:return -1.,miss
    p=support(r)
    v=r.cmd[:r.n+1,0]
    moving=(v>.05)&(np.arange(r.n+1)>r.s['a']+20)
    t=r.t[moving]
    aim=HUMAN[(r.phase[moving]*512./(2*np.pi)).astype(int)%512,0]
    delta=t[:,:2]-r.ft[moving,:,:2].mean(axis=1)
    lat=delta[:,1]*np.cos(t[:,3])-delta[:,0]*np.sin(t[:,3])
    follow=np.sqrt(np.mean((lat-aim)**2))
    tilt=np.sqrt(np.mean(t[:,4]**2))
    stance=(m['support_knee_deg'] or 25.)
    spm=m['cadence'] or 240.
    length=(p['advance_cm'] or 0.)*.01
    ratio=length/max(.14,p['speed_target'])
    interval=p['period_cv'] if p['period_cv']!=None else 1.
    diff=r.q[:,19:]-STAND[12:]-r.human;on=r.cues!=0
    pose=np.sqrt(np.mean(diff[on]**2)) if on.any() else 0.
    tilt_peak=max(0.,m['peak_deg']-7.)
    # Match actual alternate-foot spacing in addition to phase. No credit for slowing down.
    speed=abs((m['mean_forward_mps'] or 0.)-p['speed_target'])
    path=.01*m['path_mean_cm']
    stop=(1.05*m['stopped']+.82*m['pause_ok']+.72*m['precise']+1.35*math.exp(-miss/.048)+
        1.15*math.exp(-miss/.128)+.89*math.exp(-m['yaw_deg']/6.5)-1.7*min(.4,miss))
    step=(1.42*math.exp(-abs(spm-102.)/36.)+1.12*math.exp(-abs(ratio-.589)/.207)-1.14*min(.65,interval)
          -.7*(p['short_fraction'] or 0.)-.022*max(0.,spm-118.)+.45*min(1.,p['step_events']/4.))
    shape=(1.62*math.exp(-follow/.026)+.78*math.exp(-abs(p['hip_amplitude_cm']-3.1)/2.)
           +.85*math.exp(-abs(p['com_transfer_cm']-2.14)/1.69)+.52*p['correct_side']
           +.36*(p['heel_first'] or 0.)+.13*(p['toe_last'] or 0.)
           -.04*max(0.,stance-14.)-.25*abs(p['double_support']-.22))
    clean=(2.2*math.exp(-path/.098)-.025*m['joint_accel_rms']-.0023*m['slip_mm']-.92*m['rotation_rms']
           -7.8*tilt-.30*math.sqrt(tilt_peak)-5.1*speed-1.5*p['speed_rmse']-6.*pose)
    return 3.+stop+step+shape+clean,miss
