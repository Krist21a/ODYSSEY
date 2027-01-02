"""Additional metrics on independently verified positions. No control policy imports."""
import numpy as np, json
import mujoco as mj
from p202.lab.force import origin,compare
from p202.lab.metrics import filt

def calculate_kinematics(a,c):
    # Separate FK calculator. Never advances dynamics and never used to obtain forces.
    m,d,sole,_=origin(c)
    body=[m.body(n).id for n in ('torso_link','pelvis','right_shoulder_pitch_link','right_wrist_yaw_link')]
    palm=m.geom('right_palm').id
    waist=m.joint('waist_pitch_joint').qposadr[0]
    assert waist==21
    q=a['qpos'];rr=np.zeros((len(q),2,3));pos=np.zeros((len(q),3,3))
    limb=np.empty((len(q),2,3,3))
    ids=np.array([[m.body(side+'_'+name+'_link').id for name in ('hip_pitch','knee','ankle_pitch')] for side in ['left','right']])
    for i,k in enumerate(q):
        d.qpos[:]=k
        mj.mj_kinematics(m,d)
        limb[i]=d.xpos[ids]
        rr[i]=d.xmat[body[:2]].reshape(2,3,3)[:,:,2]
        pos[i,:2]=d.xpos[body[2:]]
        pos[i,2]=d.xpos[body[-1]]+d.xmat[body[-1]].reshape(3,3)@m.geom_pos[palm]
    compare('offline FK wrist',pos[:,1],a['wrists'][:,1])
    assert m.geom_bodyid[palm]==body[-1]
    ft=a['feet'].mean(2)
    center=ft.mean(1)
    length=np.linalg.norm(limb[:,:,1:]-limb[:,:,:-1],axis=-1).sum(2)
    # G1 hip pitch, roll and yaw axes are non-coincident. Use a trajectory median.
    assert np.all((length>.54)&(length<.74))
    torso,pelvis=np.degrees(np.arctan2(rr[:,:,0],rr[:,:,2])).T
    signed=100*(ft[:,1,0]-ft[:,0,0])
    return dict(leg_length_m=length.mean(1),ankle_sep_m=limb[:,0,2,0]-limb[:,1,2,0],trunk_deg=torso,pelvis_deg=pelvis,waist_deg=np.degrees(q[:,waist]),gap_cm=np.abs(signed),
      right_lead_cm=signed,width_cm=100*np.abs(ft[:,1,1]-ft[:,0,1]),com_cm=100*(a['com'][:,0]-center[:,0]),
      lateral_cm=100*(a['com'][:,1]-center[:,1]),hip_cm=100*(q[:,0]-center[:,0]),
      shoulder_cm=100*(pos[:,0,0]-center[:,0]),wrist_cm=100*(pos[:,1,0]-center[:,0]),
      palm_cm=100*(pos[:,2,0]-center[:,0]),reach_cm=100*(pos[:,2,0]-pos[:,0,0]),
      relative_wrist_cm=100*(pos[:,1,0]-pos[:,0,0]),forward_cm=100*center[:,0],
      flex_deg=np.degrees(q[:,32]))

def extend(a,f,r,events,c):
    h=calculate_kinematics(a,c)
    t=a['time'];q=a['qpos'];feet=a['feet']
    s=r.get('approach_done');op=r['operation_start']
    weights=f['palms'][1:].reshape(-1,10,2).sum(1)*.002
    weight=float(f['weight'])
    F=f['ground'][1:,:,:,:].reshape(-1,10,2,4,3).mean(1)[:,:,:,2].sum(2)/weight
    h.update(left_load=np.r_[0,F[:,0]],right_load=np.r_[0,F[:,1]],min_load=np.r_[0,F.min(1)])
    fn=['door','lever']
    for j,k in enumerate(fn):
        force=f['palms'][:,j]
        r[k+'_impulse_Ns']=.002*force.sum()
        hit=np.flatnonzero(force>.1)
        if len(hit):
            first=float(f['time2'][hit[0]])
            assert abs(first-r[k+'_contact'])<1e-7
        else:assert r[k+'_contact'] is None
    pairs=a['contact'][:-1]&a['contact'][1:]
    distance=1000*np.linalg.norm(np.diff(feet[:,:,:,:2],axis=0),axis=3)
    slide=((distance*pairs).sum(2)/np.maximum(pairs.sum(2),1)).mean(1)
    np.testing.assert_allclose(slide.sum(),r['slip_mm'],atol=1e-7,rtol=0)
    r.update(step_control_ms_p99=np.percentile(a['policy_ms'],99),
        step_control_over20=int((a['policy_ms']>20).sum()),command_count=len(a['policy_ms']))
    if s is not None:
        stride=[e for e in events if 1.<e['on_s']<s-.75]
        adjacent=[e['on_s']-p['on_s'] for p,e in zip(stride,stride[1:]) if p['side']!=e['side']]
        if adjacent:r.update(cadence_spm=60/np.median(adjacent),cadence_mean_spm=60/np.mean(adjacent))
        if stride:
            r.update(cruise_n=len(stride),stride_dx_cm=np.median([e['dx_cm'] for e in stride]),
                     clearance_mm=np.median([e['clearance_mm'] for e in stride]))
        steady=[e for e in stride if 1.50<e['on_s']<s-1.20]
        middle=(t>1.5)&(t<s-1.2)
        if steady and middle.sum()>=2:
            r['steady_cm']=np.median([e['gap_cm'] for e in steady]);r['steady_n']=len(steady)
            r['steady_mps']=np.ptp(q[middle,0])/np.ptp(t[middle])
        r['pre_slip_mm']=slide[t[1:]<s-1].sum()
        r['stop_slip_mm']=slide[(t[1:]>=s-1)&(t[1:]<s+1.2)].sum()
        r['post_slip_mm']=slide[t[1:]>=s+1.2].sum()
        run=(t>1)&(t<s-.75)
        if np.any(run):
            r['cruise_trunk_deg']=np.mean(h['trunk_deg'][run])
            r.update(stride_proxy(t,h['ankle_sep_m'],h['leg_length_m'],run))
            r['norm_step']=r['cruise_cm']/(100*np.median(h['leg_length_m'])) if r.get('cruise_cm') is not None else None
        # Same world distance instead of command-aligned window for sensitivity.
        a1=np.flatnonzero(q[:,0]>=.35);a2=np.flatnonzero(q[:,0]>=1.65)
        if len(a1) and len(a2) and a2[0]>a1[0]:
            t1,t2=t[a1[0]],t[a2[0]]
            fixed=[e['gap_cm'] for e in events if t1<=e['on_s']<t2]
            if fixed:r['fixed_step_cm']=np.median(fixed)
            r['fixed_mps']=1.30/(t2-t1)
        uninterrupted=np.all(F>.15,axis=1)
        door=r['door_contact'] if r['door_contact'] else t[-1]
        windows=[(s,s+1.2,'stop'),(op,door,'approach'),(door,r['power_on'],'work'),(r['power_on'],t[-1],'withdraw')]
        for b,e,k in windows:
            if b is None or e is None or e<b:continue
            sel=(t[1:]>=b)&(t[1:]<=e)
            if np.any(sel):r[k+'_dual']=np.mean(uninterrupted[sel])
        if r.get('anchor_s'):
            b=r['anchor_s'];sel=(t>=b)&(t<b+1)
            x=100*a['com'][sel,0]
            if len(x)>1:
                r['max_recoil_cm']=np.max(np.maximum.accumulate(x)-x)
                r['landing_travel_cm']=np.ptp(x)
    clips=[]
    def save(tag,selector=None,weight=None):
        if weight is not None:
            if weight.sum()<1e-9:return
            values={k:np.average(x[1:],weights=weight) for k,x in h.items()}
            start=t[1:][weight>0][0];end=t[1:][weight>0][-1]
        else:
            if selector is None or not np.any(selector):return
            values={k:np.median(x[selector]) for k,x in h.items()}
            start=t[selector][0];end=t[selector][-1]
        clips.append(dict(stage=tag,first_s=start,last_s=end,**values))
        r.update({tag+'_'+k:v for k,v in values.items()})
    save('quiet',(t>=.26)&(t<=.46))
    save('final',t>t[-1]-.50)
    if op is not None:
        if r['arrival'] and r['mode']!='idle':
            work=(t>=op)&(t<=(r['power_on'] or min(op+6.,t[-1])))
            r['work_lean_fixed_deg']=np.max(h['trunk_deg'][work])-np.median(h['trunk_deg'][t>t[-1]-.50]) if work.any() else None
        k=round(op/.02)
        y=q[k,3:7]; r['entry_yaw_rad']=np.arctan2(2*(y[0]*y[3]+y[1]*y[2]),1-2*(y[2]**2+y[3]**2))
        r['entry_speed_mps']=np.linalg.norm(a['qvel'][k,:2])
        r['entry_tilt_rad']=2*np.arcsin(np.minimum(1,np.linalg.norm(y[1:3])))
    for sec,k in [(s,'cmd'),(r.get('anchor_s'),'land'),(op,'entry'),(r['door_contact'],'door'),(r['lever_contact'],'lever'),(r['power_on'],'power')]:
        if sec is not None:save(k,np.arange(len(t))==round(sec/.02))
    for j,k in enumerate(fn):
        save(k+'_push',weight=weights[:,j])
        sec=r[k+'_contact']
        if sec is not None:save(k+'_pre',(t>=sec-.20)&(t<sec))
    total=weights.sum(1)
    save('push',weight=total)
    if op is not None:
        end=r['power_on'] or min(op+6.,t[-1])
        active=(t>=op)&(t<=end)
        if np.any(active) and r['arrival'] and r['mode']!='idle':
            r['work_peak_trunk_deg']=np.max(h['trunk_deg'][active])
            r['work_peak_waist_deg']=np.max(h['waist_deg'][active])
            r['work_excursion_deg']=np.ptp(h['trunk_deg'][active])
            r['work_gap_min_cm']=np.min(h['gap_cm'][active])
            r['stagger5']=int(r['work_gap_min_cm']>=5.)
            r['work_max_com_cm']=np.max(h['com_cm'][active])
            r['work_min_com_cm']=np.min(h['com_cm'][active])
            r['work_lean_deg']=r['work_peak_trunk_deg']-r['quiet_trunk_deg']
            r['work_return_deg']=r['work_peak_trunk_deg']-r['final_trunk_deg']
            r['work_back_cm']=r['work_max_com_cm']-r['final_com_cm']
    for field in ('trunk_deg','waist_deg','com_cm','shoulder_cm','palm_cm','reach_cm','gap_cm','width_cm'):
        for key,p1,p0 in [('lean','push','quiet'),('recovery','push','final'),('door_shift','door_push','entry'),
                     ('lever_shift','lever_push','entry'),('withdraw','lever_push','final'),('residual','final','quiet')]:
            one,two=p1+'_'+field,p0+'_'+field
            if one in r and two in r:r[key+'_'+field]=r[one]-r[two]
    h.update(time=t,com=a['com'],feet=feet.mean(2),contact_Ns=np.vstack((np.zeros(2),weights)))
    return clips,h

def stride_proxy(t,x,length,mask):
    # The same sagittal ankle-maxima proxy for CMU markers and simulated ankle joints.
    freq=1/(t[1]-t[0])
    half=round(.04*freq);dx=filt(x,2*half+1)
    events=[]
    for sign in (-1,1):
        v=sign*dx
        idx=np.flatnonzero((v[1:-1]>v[:-2])&(v[1:-1]>=v[2:])&(v[1:-1]>.125))+1
        chosen=[]
        for i in sorted(idx,key=lambda j:-v[j]):
            if all(abs(i-j)>.46*freq for j in chosen):chosen.append(i)
        events.extend((i,sign) for i in chosen if mask[i])
    events.sort()
    step=[t[j]-t[i] for (i,k),(j,l) in zip(events,events[1:]) if k!=l and .26<t[j]-t[i]<1.15]
    sep=np.median([abs(x[i]) for i,k in events]) if events else None
    ll=np.median(length)
    return dict(ankle_peak_n=len(events),ankle_peak_cm=100*sep if sep is not None else None,
        ankle_spm=60/np.median(step) if len(step)>=2 else None,leg_m=ll,
        ankle_ratio=sep/ll if sep is not None else None)

def reference(src):
    with np.load(src) as z:
        q=z['world'];t=z['time']
        assert float(z['fps'])==120
    u=q[75,0,:2]-q[0,0,:2];u=u/np.linalg.norm(u)
    dx=(q[:,3,:2]-q[:,7,:2])@u
    chain=q[:,[[1,2,3],[5,6,7]]]
    length=np.linalg.norm(chain[:,:,1:]-chain[:,:,:-1],axis=-1).sum(2)
    return dict(mps=(q[-1,0,:2]-q[0,0,:2])@u/(t[-1]-t[0]),samples=len(t),
                **stride_proxy(t,dx,length,np.ones(len(t),bool)))
