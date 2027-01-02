"""Common terminal and in-motion criteria frozen before drawing the test episodes."""
from lab import *
import math
from field import layout
# X beyond which both feet must be fully clear. The back edge is conservatively
# approximated by subtracting 9 cm from the mean of the four contact spheres.
EXITS={'shards':.703,'sill':.385,'gap':.505,'riser':.45,'high':.45,'lane':1.03,'route':1.61}
def goal(s,t):
    time=np.clip((np.arange(len(t))-s['a'])*DT,0,(s['b']-s['a'])*DT)
    a=t[0,3];theta=a+s['w']*time
    if s['w']:
        x=(np.sin(theta)-math.sin(a))*(s['v']/s['w'])
        y=(math.cos(a)-np.cos(theta))*(s['v']/s['w'])
    else:
        x=time*s['v']*math.cos(a);y=time*s['v']*math.sin(a)
    return np.stack([x+t[0,0],y+t[0,1],theta],axis=1)

def moving_windows(t,ct,s):
    # 20 intervals = 400 ms; window is labeled by its start index.
    width=20
    if len(t)<=width:return np.zeros(0,dtype=bool)
    k=t[:,:2]
    delta=(k[width:]-k[:-width])/(width*DT)
    ang=(t[width:,3]+t[:-width,3])*.5
    vel=delta[:,0]*np.cos(ang)+delta[:,1]*np.sin(ang)
    side=delta[:,1]*np.cos(ang)-delta[:,0]*np.sin(ang)
    turn=(t[width:,3]-t[:-width,3])/(width*DT)
    span=np.lib.stride_tricks.sliding_window_view
    planted=span(ct,width+1,axis=0)
    both=(planted.any(-1)&(~planted).any(-1)).all(1)
    return ((vel>=.5*s['v'])&(vel<=1.5*s['v']+.035)&(abs(side)<=.13)&
            (abs(turn-s['w'])<=.33)&(span(t[:,4],width+1).max(-1)<=np.deg2rad(10))&both)

def stats(run,s):
    t,ct,feet,low,fall,wall,bad,hit=run
    n=len(t)-1;kind=s['terrain'];a=s['a'];b=s['b']
    z,ref=features(run,s)
    progress=z[-1,0]
    plan=goal(s,t)
    # Always measure against the commanded final pose, even on a truncated trace.
    gx,gy,ga=goal(s,np.repeat(t[:1],b+1,axis=0))[-1]
    pose_err=math.hypot(t[-1,0]-gx,t[-1,1]-gy)
    yaw_err=abs(t[-1,3]-ga)
    tail=t[-11:]
    stopped=bool(not fall and ct[-11:].all() and np.all(tail[:,4]<=np.deg2rad(5.)) and
                np.all(tail[:,8]<=.5) and tail[:,10].mean()<=.08)
    ok=moving_windows(t,ct,s)
    windows=[];phases=[]
    for j,(at,amp,angle0) in enumerate(s['pulses']):
        begin=at+5
        until=min(n,b,s['pulses'][j+1][0] if j+1<len(s['pulses']) else b)
        possible=np.flatnonzero(ok[begin:max(begin,until-20+1)])
        windows.append(round((possible[0]+20)*DT,4) if possible.size else None)
        phases.append(('air','single','double')[int(ct[at].sum())] if at<n else 'missed')
    through=bool(n>=b and ok[a:max(a,b-19)].any() and all(x is not None for x in windows))
    # Successful stop tests permit no commanded movement window after the braking impulse.
    if s.get('brake',False): through=bool(n>=b and ok[a:max(a,b-19)].any())
    goal_ok=bool(pose_err<=.20 and yaw_err<=.35)
    exit_x=float(feet[-1,:,0].min()-.09)
    blocked=wall or bad
    if kind!='flat':
        idx={x[0]:i for i,x in enumerate(layout(kind))}
        blocked=blocked or idx.get('bottom',-1) in hit
        passed=bool(exit_x>=EXITS[kind])
        success=bool(stopped and passed and not blocked and abs(t[-1,1])<=.19 and yaw_err<=.36)
    else:
        passed=False
        success=bool(stopped and goal_ok and through)
    slip=t[:,9].sum()*1000
    return dict(seed=s['seed'],n=n,duration=round(n*DT,3),survival=int(not fall),stop=int(stopped),
      v=s['v'],w=s['w'],g=s['g'],mu=s['mu'],terrain=kind,
      x=float(t[-1,0]),y=float(t[-1,1]),heading_deg=math.degrees(t[-1,3]-t[0,3]),
      progress=float(progress),target_x=float(gx),target_y=float(gy),
      miss_m=float(pose_err),yaw_error_deg=math.degrees(yaw_err),
      peak_deg=math.degrees(float(t[:,4].max())),slip_mm=float(slip),
      max_drift_m=float(np.linalg.norm(t[:,:2]-plan[:,:2],axis=1).max()),
      follow=int(through),route=int(goal_ok and stopped),wall=int(wall),unsafe_contact=int(blocked),
      rear_x=exit_x,crossed=int(passed),success=int(success),
      pulse1=s['pulses'][0][1] if windows else None,pulse2=s['pulses'][1][1] if len(windows)>1 else None,
      phase1=phases[0] if phases else '',phase2=phases[1] if len(phases)>1 else '',
      reacquire_s=windows[0] if windows and not s.get('brake') else None,
      reacquire2_s=windows[1] if len(windows)>1 else None,
      reason='fall' if fall else 'contact' if blocked else 'short' if kind!='flat' and not passed else
             'not_stopped' if not stopped else 'missed_window' if kind=='flat' and not through else
             'pose' if not success else 'pass')
