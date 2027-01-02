"""Noncyclic reference windows for turns, initiation and braking. Never reads a test trial."""
try:from .gait_reference import *
except ImportError:from gait_reference import *

def sustained(v,level,count):
    return np.flatnonzero(np.convolve((v>level).astype(int),np.ones(count,dtype=int),mode='valid')==count)
def resample(d,first,last,n=201):
    time=np.linspace(first,last,n)
    return {k:np.interp(time,np.arange(len(x)),x) for k,x in d.items()}
def traverse():
    outputs={};meta={}
    for key,task in [('16_27','turn_left'),('16_29','turn_right'),('82_08','start'),('16_33','stop')]:
        assert key in SUPPORT
        z,d,info=clip(key)
        dt=1./float(z['fps'])
        # Heading and signed body-line angles are unwrapped in the same world frame.
        yaw=sm(z['yaw'],1./dt,.075)
        d['yaw_rel_rad']=yaw-yaw[0]
        d['yaw_rate_rps']=np.gradient(yaw,dt)
        d['progress_m']=np.r_[0.,np.cumsum(norm(np.diff(sm(z['root'][:,:2],1./dt,.055),axis=0)))]
        v=d['body_speed_mps']
        n=len(v)
        if task.startswith('turn'):
            trigger=int(np.argmax(np.abs(d['yaw_rate_rps'])))
            first=0;last=n-1
            kind='largest absolute smoothed yaw rate'
            sign=1 if task.endswith('left') else -1
            # Regression on angular velocity. This is a coupling coefficient, not a causal delay.
            twist=d['shoulder_hip_yaw_rad']
            omega=d['yaw_rate_rps']
            info['yaw_coupling_s']=float((twist-twist[:15].mean())@omega/(omega@omega))
            info['yaw_change_rad']=float(z['yaw'][-1]-z['yaw'][0])
            info['turn_peak_rps']=float(omega[trigger])
            assert omega[trigger]*sign>0
            info['intervals']=intervals(z['extrema'])
        else:
            count=15;high=sustained(v,.18,count)
            if task=='start':
                trigger=int(high[0]);first=max(0,trigger-120);last=min(n-1,trigger+180)
                kind='first of 15 consecutive frames above 0.18 m/s'
                quiet=slice(60,900)
            else:
                trigger=int(high[-1]+count);first=max(0,trigger-180);last=min(n-1,trigger+48)
                kind='one frame after last 15-frame run above 0.18 m/s'
                quiet=slice(n-48,n)
            info['quiet_interval']=[quiet.start,quiet.stop]
            info['median_quiet_knee_rad']=float(np.median(np.r_[d['L_knee_rad'][quiet],d['R_knee_rad'][quiet]]))
        info.update(window=[first,last],trigger_frame=trigger,window_s=(last-first)*dt,trigger_s=trigger*dt,
                    trigger_definition=kind,trigger_fraction=(trigger-first)/(last-first),
                    speed_at_event_mps=float(v[trigger]))
        d['time_s']=(np.arange(n)-trigger)*dt
        d['progress_m']-=d['progress_m'][first]
        part=resample(d,first,last)
        for k,arr in part.items():
            outputs[task+'__'+k]=arr
        meta[task]=info
        print(task,key,first,last,trigger,round(trigger*dt,3),
              'event speed %.3f'%v[trigger],'twist gain',info.get('yaw_coupling_s'))
    # Mirror the right turn, then average the two performances at matched fractional duration.
    # Keep the raw right-turn trace separately. Left-positive lateral/axial signals change sign.
    for field in d:
        other=('R_' if field[:2]=='L_' else 'L_')+field[2:] if field[:2] in ('L_','R_') else field
        sign=-1. if field in ODD+['yaw_rel_rad','yaw_rate_rps'] else 1.
        outputs['mean_left_turn__'+field]=.5*(outputs['turn_left__'+field]+sign*outputs['turn_right__'+other])
    np.savez_compressed(HERE/'maneuvers.npz',fraction=np.linspace(0.,1.,201),**outputs)
    (HERE/'maneuvers.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':traverse()
