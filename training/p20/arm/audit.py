"""Replay an entire FIRST LIGHT recording using only the seeded reset and 29 actuator targets.
No imports from the trial recorder, locomotion or manipulation controller. No object writes.
CLI: python -B p20/arm/audit.py p20/run/dev/2015011_transfer.npz [--out audit.json]
"""
from pathlib import Path
import argparse,sys,hashlib,math,json
import numpy as np
import mujoco as mj
T=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(T))
from p116.cabinet import build,Monitor

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def check(ok,msg):
    if not ok:raise ValueError(msg)

def compare(k,a,b):
    check(np.array_equal(a,b),f'{k} failed exact replay')

def origin(c):
    x,y=c['dist']+.285,c['side']-.120
    m=build(x=x,y=y,resistance=c['resistance'],gravity=c['g'],locked=c['locked'])
    d=mj.MjData(m)
    check((m.nq,m.nv,m.nu,m.neq)==(38,37,29,0),'unexpected model shape or equality constraints')
    check(m.jnt_type[0]==mj.mjtJoint.mjJNT_FREE,'expected free pelvis')
    check(m.opt.timestep==.002 and np.all(m.actuator_trnid[:,0]==np.arange(1,30)),'unexpected motors or time step')
    check(m.jnt_qposadr[-2:].tolist()==[36,37],'fixture joint order')
    feet=np.asarray([[i for i in range(m.ngeom) if m.geom_bodyid[i]==m.body(name+'_ankle_roll_link').id and m.geom_type[i]==mj.mjtGeom.mjGEOM_SPHERE] for name in ('left','right')])
    check(feet.shape==(2,4),'unexpected sole geometry')
    m.geom_friction[feet,0]=c['mu']
    mj.mj_resetDataKeyframe(m,d,m.key("stand").id)
    if c.get('jitter',True):
        rng=np.random.default_rng(c['seed'])
        mj.mju_quatIntegrate(d.qpos[3:7],rng.uniform(-.008,.008,3),1.)
        d.qpos[7:36]+=rng.uniform(-.004,.004,29)
        d.qvel[3:6]=rng.uniform(-.018,.018,3)
    mj.mj_fwdPosition(m,d)
    d.qpos[2]+=.00004-np.min(d.geom_xpos[feet,2]-m.geom_size[feet,0])
    mj.mj_forward(m,d)
    return m,d,feet,x

def within_limits(fd,fl,a,vel):
    # Reconstruct the passive contact chain separately, without using Monitor flags.
    gd,gl=a.T
    def confirmed(f,allowed):
        ok=(f>=.065)&allowed
        return (np.cumsum(ok)>=2)&(np.cumsum(f*ok)*.002>=.001)
    hit_d=confirmed(fd,True)
    opened=np.maximum.accumulate(hit_d&(gd>=.55))
    hit_l=confirmed(fl,opened&(gd>=.55))
    detained=hit_l&(gd>=.55)&(gl>=.414)&(np.abs(vel)<.45)
    blocked=np.maximum.accumulate(np.where(detained,-1,np.arange(len(detained))))
    streak=np.arange(len(detained))-blocked
    lit=np.maximum.accumulate(streak>=70)
    return np.column_stack((opened,lit)),dict(door_contact=hit_d,door_open=opened,lever_contact=hit_l,power_on=lit),streak

def audit(path):
    path=Path(path)
    with np.load(path,allow_pickle=False) as src:a=dict(src)
    c=json.loads(str(a['scenario']));r=json.loads(str(a['result']))
    n=len(a['ctrl'])-1
    check(n==r['steps'] and n>0,'unexpected timing')
    compare('20 ms time',a['time'],np.arange(n+1)*.020)
    compare('2 ms time',a['time2'],np.arange(10*n+1)*.002)
    state_hash=hashlib.sha256(b''.join(a[k].tobytes() for k in ('qpos','qvel','ctrl','contacts2','device2','power2'))).hexdigest()
    check(state_hash==r['hash'],'recording fingerprint mismatch')
    m,d,feet,x=origin(c);mon=Monitor(m)
    check(a['ctrl'].shape==(n+1,29) and np.all(np.isfinite(a['ctrl'])),'invalid actuator samples')
    check(np.all(a['ctrl']>=m.actuator_ctrlrange[:,0]) and np.all(a['ctrl']<=m.actuator_ctrlrange[:,1]),'actuator outside range')
    compare('reset ctrl',d.ctrl,a['ctrl'][0])
    h=10*n+1
    floor=m.geom('floor').id
    labels=[m.geom(i).name for i in range(m.ngeom)]
    fixture=np.array([o.startswith('cab_') for o in labels])
    palms={m.geom(s+'_palm').id for s in ('left','right')}
    wrist=[m.body(s+'_wrist_yaw_link').id for s in ('left','right')]
    q=np.empty((n+1,38));v=np.empty((n+1,37))
    foot=np.empty((n+1,2,4,3));touch=np.empty((n+1,2,4),bool)
    wristlog=np.empty((n+1,2,3));motor=np.empty((n+1,29));com=np.empty((n+1,3))
    reports=np.zeros((h,2),bool);angles=np.zeros((h,2));speed=np.zeros(h)
    forces=np.zeros((h,2));monitor_forces=np.zeros((h,2))
    surfaces=[];other=[];w=np.zeros(6);extra=0.
    for i in range(n+1):
        if i:
            # The first ctrl sample belongs to the initial stand keyframe.
            d.ctrl[:]=a['ctrl'][i]
            for t in range(10*i-9,10*i+1):
                mj.mj_step(m,d)
                mon.step(d)
                reports[t]=mon.opened,mon.power
                monitor_forces[t]=mon.fd,mon.fl
                angles[t]=d.qpos[36:38];speed[t]=d.qvel[36]
                pairs=d.contact.geom
                for k in np.flatnonzero(fixture[pairs].any(axis=1)):
                    g0,g1=map(int,pairs[k])
                    obj,robot=(g0,g1) if fixture[g0] else (g1,g0)
                    if fixture[robot]:continue
                    mj.mj_contactForce(m,d,k,w)
                    surfaces.append([t,obj,robot,*d.contact.pos[k],d.contact.dist[k],*w[:3]])
                    typ=labels[obj]
                    if robot in palms and typ in ('cab_door','cab_door_pad','cab_lip'):forces[t,0]+=max(0.,w[0])
                    elif robot in palms and typ=='cab_lever_pad':forces[t,1]+=max(0.,w[0])
                    else:other.append((typ,robot,w[0]))
                    if robot not in palms:extra=max(extra,w[0])
            mj.mj_fwdPosition(m,d)
        q[i]=d.qpos;v[i]=d.qvel;foot[i]=d.geom_xpos[feet];wristlog[i]=d.xpos[wrist];motor[i]=d.actuator_force;com[i]=d.subtree_com[1]
        hits=np.zeros(m.ngeom,dtype=bool)
        pairs=d.contact.geom
        hits[pairs[pairs[:,0]==floor,1]]=True;hits[pairs[pairs[:,1]==floor,0]]=True
        touch[i]=hits[feet]
    check(not d.warning.number.any(),'integration warning')
    check(not d.xfrc_applied.any() and not d.qfrc_applied.any(),'unexpected direct force')
    surface=np.asarray(surfaces).reshape(-1,10)
    for key,b in [('qpos',q),('qvel',v),('feet',foot),('contact',touch),('wrists',wristlog),('com',com),('actuator_force',motor),('device2',angles),('power2',reports),('contacts2',forces)]:
        compare(key,a[key],b)
    if 'fixture_contacts' in a:compare('fixture_contacts',a['fixture_contacts'],surface)
    compare('force monitor',monitor_forces,forces)
    check(mon.events==r['events'],'monitor event values')
    gate,edges,streak=within_limits(*forces.T,angles,speed)
    compare('independent latch',gate,reports)
    verified={k:int(np.argmax(z)) for k,z in edges.items() if z.any()}
    check(verified=={e['kind']:round(e['t']/.002) for e in mon.events},'event order and times')
    active=touch[1:]&touch[:-1]
    movement=np.linalg.norm(np.diff(foot[...,:2],axis=0),axis=-1)
    slip=500.*np.sum((movement*active).sum(2)/np.maximum(1,active.sum(2)))
    depth=-1000.*min(0.,surface[:,6].min()) if len(surface) else 0.
    tilt=np.array([2*math.asin(min(1.,math.hypot(p[4],p[5]))) for p in q])
    fall=bool(q[-1,2]<.58 or tilt[-1]>.78)
    dual=float(touch[-50:].any(2).all(1).mean())
    posture=tilt[-50:].max()
    vmax=np.linalg.norm(v[-50:,:2],axis=1).max()
    stable=bool(not fall and len(q)>50 and posture<.15 and dual>=.96 and vmax<.085)
    clear=bool(forces[-500:].max()<.1 and wristlog[-50:,:,0].max()<x-.055)
    metrics=dict(slip_mm=float(slip),max_depth_mm=float(depth),extra_impact_N=float(extra),end_double_support=dual,end_speed_max=float(vmax),tilt_end_deg=math.degrees(posture),door_peak_N=float(forces[:,0].max()),lever_peak_N=float(forces[:,1].max()),contact_impulse_Ns=float(forces.sum()*.002))
    for k,t in metrics.items():
        if k in r:check(abs(t-r[k])<1e-9,'mismatch '+k)
    check((stable,clear,fall,mon.power,mon.opened)==(r['stable'],r['cleared'],r['fall'],r['power'],r['opened']),'end state mismatch')
    if mon.power:
        check(list(verified)==['door_contact','door_open','lever_contact','power_on'],'missing physical precursor')
        check(streak[verified['power_on']]==70,'stability before light')
    return dict(verified=True,source=path.name,source_sha256=digest(path),trace_sha256=state_hash,model_code_sha256=digest(T/'p116'/'cabinet.py'),mujoco=mj.__version__,
        policy=str(a['policy']),seed=c['seed'],mode=c['mode'],gravity=c['g'],ctrl_steps=n,substeps=h-1,actuators=m.nu,free_base=True,
        max_state_error=0.,max_force_error_N=0.,fixture_contact_rows=len(surface),fixture_full_trace_checked='fixture_contacts' in a,
        other_fixture_pairs=sorted(set((o,int(k)) for o,k,_ in other)),events_2ms=verified,events_s={k:round(t*.002,3) for k,t in verified.items()},
        latch_hold_steps=(70 if mon.power else None),power=mon.power,opened=mon.opened,stable=stable,cleared=clear,fall=fall,recorded_task_success=r['success'],**metrics)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path);parser.add_argument('--out','-o',type=Path)
    args=parser.parse_args()
    data=audit(args.path)
    s=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)
    if args.out:
        check(args.out.suffix.lower()=='.json','write only to an explicit JSON destination')
        args.out.parent.mkdir(exist_ok=True,parents=True)
        args.out.write_text(s+'\n',encoding='utf8')
    print(s)
