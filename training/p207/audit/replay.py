"""Independent actuator-only audit. Never import the controller or initialize from recorded states."""
from pathlib import Path
import json,sys,hashlib,os,math,time
for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[env]='1'
import numpy as np
import mujoco as mj
HERE=Path(__file__).resolve().parent
T=HERE.parents[1]
sys.path.insert(0,str(T))
from p20.arm.audit import origin,check,compare,digest
from p204.lab.sole import FootMeter

def provenance():
    files=[Path(__file__),T/'p20/arm/audit.py',T/'p204/lab/sole.py',T/'p116/cabinet.py',T.parent/'ASTERIA/assets/unitree_g1/g1.xml']
    return dict(code={os.path.relpath(p,T).replace(os.sep,'/'):digest(p) for p in files},
                mujoco=mj.__version__,numpy=np.__version__)

def read(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)
def scalar(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x))
def save(path,row):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(row,ensure_ascii=False,indent=2,allow_nan=False,default=scalar)+'\n','utf8')
def sha(*values):
    h=hashlib.sha256()
    for v in values:h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()
def median(v):
    return float(np.median(v)) if len(v) else None

def replay(a,independent=False):
    c=json.loads(str(a['scenario']))
    check(c.get('flat',False),'requires flat without cabinet')
    model=dict(c,dist=500.)
    if independent:
        check(c['g']==9.81 and not c['locked'] and c.get('jitter',True),'wrong G1 plant')
        model.update(side=0.,resistance=1.)
    m,d,feet,_=origin(model)
    ids=np.asarray([j for j in range(m.ngeom) if m.geom(j).name.startswith('cab_')])
    check(len(ids)>0,'missing passive cabinet')
    m.geom_contype[ids]=m.geom_conaffinity[ids]=0
    m.geom_rgba[ids,3]=0.
    check(np.allclose(m.opt.gravity,[0,0,-c['g']]),'gravity')
    n=len(a['time'])
    check(n>1 and a['ctrl'].shape==(n,29),'missing 29D command or initial sample')
    for key,size in (('qpos',38),('qvel',37),('ctrl',29)):
        check(a[key].shape==(n,size) and np.isfinite(a[key]).all(),key+' shape/finiteness')
    check(np.allclose(a['time'],.02*np.arange(n),rtol=0.,atol=1e-8),'state timestamps')
    compare('initial stand command',d.ctrl,a['ctrl'][0])
    u=a['ctrl'][1:]
    check(np.all(u>=m.actuator_ctrlrange[:,0]) and np.all(u<=m.actuator_ctrlrange[:,1]),'out-of-range command')
    for key in ('xfrc_applied','qfrc_applied','fixture_contacts','contacts2','power2'):
        if key in a:check(not a[key].any(),key+' should be zero')
    floor=m.geom('floor').id
    meter=FootMeter(m,feet)
    loads=np.zeros((n,10,7))
    q=np.empty((n,38));v=np.empty((n,37))
    foot=np.empty((n,2,4,3));touch=np.empty((n,2,4),bool)
    com=np.empty((n,3));mot=np.empty((n,29))
    limbs=np.empty((n,4))
    body=[m.body(side+'_'+joint+'_link').id for joint in ('ankle_roll','wrist_yaw') for side in ('left','right')]
    for k in range(n):
        if k:
            d.ctrl[:]=u[k-1]
            for j in range(10):
                mj.mj_step(m,d)
                loads[k,j]=meter.step(d)
            mj.mj_fwdPosition(m,d)
        q[k]=d.qpos;v[k]=d.qvel
        limbs[k]=d.xpos[body,0]
        foot[k]=d.geom_xpos[feet];com[k]=d.subtree_com[1];mot[k]=d.actuator_force
        pairs=d.contact.geom
        hits=np.zeros(m.ngeom,bool)
        hits[pairs[pairs[:,0]==floor,1]]=True
        hits[pairs[pairs[:,1]==floor,0]]=True
        touch[k]=hits[feet]
    check(not d.warning.number.any(),'solver warning')
    check(not d.xfrc_applied.any() and not d.qfrc_applied.any(),'external forces')
    check(abs(d.time-a['time'][-1])<1e-7,'terminal time')
    vals=dict(qpos=q,qvel=v,feet=foot,contact=touch,com=com,actuator_force=mot)
    for name,b in vals.items():
        if name in a:compare(name,a[name],b)
    vals.update(loads_2ms=loads,limbs=limbs,sole_radius=m.geom_size[feet,0],weight=m.body_subtreemass[1]*c['g'],
                time=a['time'],ctrl=a['ctrl'],case=c,reported=json.loads(str(a['result'])))
    return vals

def measures(b):
    q=b['qpos'];v=b['qvel'];t=b['time'];c=b['case'];r=b['reported']
    tilt=2*np.arcsin(np.minimum(1.,np.linalg.norm(q[:,4:6],axis=1)))
    down=b['contact'].any(2);load=b['loads_2ms'];f=b['feet'].mean(2)
    fall=(q[:,2]<.58)|(tilt>.78)
    length=float(q[-1,0]-q[0,0])
    # Retain P206's touchdown definition: at least four consecutive missing 50 Hz samples.
    stop=r.get('approach_done')
    if stop is None and r.get('stop',-1) is not None and r.get('stop',-1)>=0:stop=r['stop']*.02
    boundary=float(t[-1] if stop is None else stop)
    hi=min(t[-1],boundary)-.75
    mask=(t>1.)&(t<hi)
    steps=[]
    for j in range(2):
        last=0
        for k in np.flatnonzero(down[:,j]):
            if k-last>=5 and t[k]>.65 and t[k]<boundary+1.:
                steps.append([t[k],100*(f[k,j,0]-f[k,1-j,0]),j])
            last=k
    steps.sort()
    cruise=[s for s in steps if 1.<s[0]<hi]
    gap=median([s[1] for s in cruise])
    dt=median(np.diff([s[0] for s in cruise]))
    vel=np.linalg.norm(v[:,:2],axis=1)
    stable=bool(not fall[-1] and len(t)>50 and tilt[-50:].max()<.15 and down[-50:].all(1).mean()>=.96 and vel[-50:].max()<.085)
    nonzero=np.flatnonzero(fall)
    speed=float(np.ptp(t[mask])) if mask.any() else 0.
    vx=float(np.diff(q[mask,0]).sum()/speed) if speed>0. else None
    weight=b['weight']
    slip=float(load[1:,:,0].sum()*.002*1000.)
    work=float(np.abs(b['actuator_force'][1:]*v[1:,6:35]).sum()*.02)
    clear=(b['feet'][:,:,:,2]-b['sole_radius']).min(2)
    side=c['side']
    yaw=np.arctan2(2*(q[:,3]*q[:,6]+q[:,4]*q[:,5]),1.-2*(q[:,5]**2+q[:,6]**2))
    distance=np.linalg.norm(q[:,:2]-[c['dist'],side],axis=1)
    reached=(distance<.060)&(np.abs(yaw)<.18)&(tilt<.15)&(vel<.10)
    dock=np.flatnonzero(reached)
    in_goal=bool(len(dock) and stable and not fall.any())
    # Common endpoint rule as a separate sensitivity test; a transient pass is insufficient.
    kept=bool(in_goal and reached[-1])
    stopwindow=(t>boundary-.10)&(t<boundary+1.05)
    back=float((np.maximum.accumulate(q[stopwindow,0])-q[stopwindow,0]).max()) if stopwindow.any() else None
    sway=float(np.ptp(b['com'][stopwindow,1])*100) if stopwindow.any() else None
    leg=b['com'][:,1]-f[:,:,1].mean(1)
    la,ra,lw,rw=b['limbs'][mask].T
    stride=la-ra;arms=rw-lw
    usable=len(cruise)>=3 and np.std(arms)>1.e-6 and np.std(stride)>1.e-6
    contra=float(np.corrcoef(stride,arms)[0,1]) if usable else None
    amp=float(np.ptp(np.percentile(arms,[5,95]))*100) if usable else None
    joint_acc=np.diff(v[:,6:35],axis=0)/.02
    jerk=np.diff(joint_acc,axis=0)/.02
    cruise_jerk=float(np.sqrt(np.mean(jerk[mask[1:-1]]**2))) if mask[1:-1].any() else None
    row=dict(seed=c['seed'],request=c.get('request'),goal=c.get('dist'),ticks=len(t),duration=t[-1],
        reset_sha256=sha(q[0],v[0],b['ctrl'][0]),state_sha256=sha(q,v,b['ctrl']),
        exact=True,travel_m=length,end_offset_y_cm=100*(q[-1,1]-side),fall_any=fall.any(),
        first_fall_s=t[nonzero[0]] if len(nonzero) else None,max_tilt_deg=np.degrees(np.max(tilt)),
        min_z_m=q[:,2].min(),end_1s_stable=stable,cruise_window_s=speed,cruise_mps=vx,step_cm=gap,
        cadence_spm=60./dt if dt and dt>0 else None,cruise_hits=len(cruise),all_hits=len(steps),
        short_hits=sum(s[1]<9. for s in cruise),peak_bw=load[:,:,1].max(),slip_mm=slip,
        slip_mm_m=slip/length if length>.10 else None,abs_work_J=work,abs_work_J_m=work/length if length>.10 else None,
        com_std_cm=100*np.std(leg[mask]) if mask.any() else None,
        pelvis_height_cm=100*median(q[mask,2]) if mask.any() else None,
        contra_r=contra,wrist_spread_cm=amp,joint_jerk_rms=cruise_jerk,
        dual_fraction=down[mask].all(1).mean() if mask.any() else None,
        flight_fraction=(~down[mask].any(1)).mean() if mask.any() else None,
        clearance_p95_cm=100*np.percentile(clear[mask],95) if mask.any() else None,
        goal_once=bool(len(dock)),goal_once_and_stable=in_goal,goal_at_end_and_stable=kept,
        first_goal_s=t[dock[0]] if len(dock) else None,final_error_cm=100*distance[-1],
        min_error_cm=100*distance.min(),final_yaw_deg=np.degrees(yaw[-1]),
        stop_sway_cm=sway if stop is not None else None,stop_s=stop,
        stop_back_mm=1000*back if back is not None and stop is not None else None,
        reported_success=r.get('success'),reported_fall=r.get('fall'))
    aux=dict(steps=np.array(steps).reshape(-1,3),grf=load[:,:,4:6].mean(1)*weight,
             com=b['com'],feet=b['feet'],touch=b['contact'],time=t)
    return row,aux
def inspect(path):
    path=Path(path).resolve()
    independent=bool(path.parent.name=='traces' and path.parent.parent.name=='p207' and not path.stem.endswith('_P206'))
    b=replay(read(path),independent=independent)
    row,aux=measures(b)
    row.update(path=path.relative_to(T).as_posix(),sha256=digest(path),fixed_passive_cabinet=independent)
    return row,aux
if __name__=='__main__':
    for arg in sys.argv[1:]:
        begin=time.perf_counter()
        row,aux=inspect(arg)
        print(json.dumps(row,default=scalar,allow_nan=False),round(time.perf_counter()-begin,2),flush=True)
