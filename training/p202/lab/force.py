"""Reconstruct P20/201/202 GRFs and whole-body momentum under actuator-only replay."""
from pathlib import Path
import sys, hashlib, json
import mujoco as mj
import numpy as np
O=Path(__file__).resolve().parent
T=O.parents[1]
sys.path.insert(0,str(T))
from p20.arm.audit import origin, compare, check, within_limits, digest

def replay(a):
    c=json.loads(str(a['scenario']))
    r=json.loads(str(a['result']))
    m,d,feet,_=origin(c)
    n=len(a['ctrl'])-1
    check(n==r['steps'] and n>0,'unexpected timing')
    compare('20 ms time',a['time'],np.arange(n+1)*.020)
    compare('2 ms time',a['time2'],np.arange(10*n+1)*.002)
    state_hash=hashlib.sha256(b''.join(a[k].tobytes() for k in ('qpos','qvel','ctrl','contacts2','device2','power2'))).hexdigest()
    check(state_hash==r['hash'],'recording fingerprint mismatch')
    check(a['ctrl'].shape==(n+1,29) and np.all(np.isfinite(a['ctrl'])),'invalid actuator samples')
    check(np.all(a['ctrl']>=m.actuator_ctrlrange[:,0]) and np.all(a['ctrl']<=m.actuator_ctrlrange[:,1]),'actuator outside range')
    compare('reset ctrl',d.ctrl,a['ctrl'][0])
    labels=[m.geom(i).name for i in range(m.ngeom)]
    fixture=set(i for i,s in enumerate(labels) if s.startswith('cab_'))
    palms={m.geom(s+'_palm').id for s in ('left','right')}
    wrist=[m.body(s+'_wrist_yaw_link').id for s in ('left','right')]
    floor=m.geom('floor').id
    ids={int(g):(s,b) for s,ff in enumerate(feet) for b,g in enumerate(ff)}
    mass=float(m.body_subtreemass[1])
    check(abs(mass-np.sum(m.body_mass[1:m.body('cabinet').id]))<1e-8,'mass mismatch')
    n2=10*n+1
    foot=np.empty_like(a['feet']);com=np.empty_like(a['com']);wr=np.empty_like(a['wrists'])
    q=np.empty_like(a['qpos']);v=np.empty_like(a['qvel'])
    ground=np.zeros((n2,2,4,3));mom=np.zeros((n2,2,2));touch=np.zeros((n2,2,4),bool)
    p=np.empty_like(com);L=np.empty_like(com)
    contact=np.zeros((n2,2));angles=np.zeros((n2,2));speed=np.zeros(n2)
    fixture_vec=np.zeros((n2,3))
    w=np.empty(6);other=[];extra_ground=[];surface=[]
    motor=np.empty_like(a['actuator_force']);down=np.empty_like(a['contact'])
    for i,u in enumerate(a['ctrl']):
        if i:
            d.ctrl[:]=u
            for j in range(10*i-9,10*i+1):
                mj.mj_step(m,d)
                angles[j]=d.qpos[36:38];speed[j]=d.qvel[36]
                for k,(g,h) in enumerate(d.contact.geom):
                    if g==floor or h==floor:
                        obj=h if g==floor else g
                        if obj not in ids:
                            extra_ground.append((j,int(obj)));continue
                        s,b=ids[obj]
                        mj.mj_contactForce(m,d,k,w)
                        row=d.contact[k]
                        f=(row.frame.reshape(3,3).T@w[:3])*(1 if g==floor else -1)
                        ground[j,s,b]+=f
                        mom[j,s]+=f[2]*row.pos[:2]
                        touch[j,s,b]=True
                    elif g in fixture or h in fixture:
                        obj,robot=(g,h) if g in fixture else (h,g)
                        if robot in fixture:continue
                        mj.mj_contactForce(m,d,k,w)
                        surface.append((j,obj,robot,*d.contact.pos[k],d.contact.dist[k],*w[:3]))
                        fixture_vec[j]+=(d.contact[k].frame.reshape(3,3).T@w[:3])*(1 if g==obj else -1)
                        typ=labels[obj]
                        if robot in palms and typ in ('cab_door','cab_door_pad','cab_lip'):contact[j,0]+=max(0.,w[0])
                        elif robot in palms and typ=='cab_lever_pad':contact[j,1]+=max(0.,w[0])
                        else:other.append((j,typ,int(robot),float(w[0])))
            mj.mj_fwdPosition(m,d)
        mj.mj_fwdVelocity(m,d)
        mj.mj_subtreeVel(m,d)
        q[i]=d.qpos;v[i]=d.qvel
        motor[i]=d.actuator_force
        hit=np.zeros(m.ngeom,bool)
        pairs=d.contact.geom
        hit[pairs[pairs[:,0]==floor,1]]=True;hit[pairs[pairs[:,1]==floor,0]]=True
        down[i]=hit[feet]
        foot[i]=d.geom_xpos[feet];wr[i]=d.xpos[wrist];com[i]=d.subtree_com[1]
        p[i]=mass*d.subtree_linvel[1];L[i]=d.subtree_angmom[1]
    check(not d.warning.number.any(),'integration warning')
    check(not d.xfrc_applied.any() and not d.qfrc_applied.any(),'unexpected direct force')
    power,chain,streak=within_limits(contact[:,0],contact[:,1],angles,speed)
    events={k:int(np.argmax(h)) for k,h in chain.items() if h.any()}
    check(events=={e['kind']:round(e['t']/.002) for e in r['events']},'event order or times')
    if 'fixture_contacts' in a:compare('cabinet contacts',a['fixture_contacts'],np.asarray(surface).reshape(-1,10))
    compare('contact',a['contact'],down);compare('actuator_force',a['actuator_force'],motor)
    for key,b in [('qpos',q),('qvel',v),('feet',foot),('wrists',wr),('com',com),('device2',angles),('power2',power),('contacts2',contact)]:
        compare(key,a[key],b)
    return dict(mass=mass,weight=mass*c['g'],time2=a['time2'],time=a['time'],sphere_id=feet,radius=m.geom_size[feet,0],touch=touch,
        ground=ground,moment_xy=mom,momentum=p,angular=L,cabinet=fixture_vec,palms=contact,other=json.dumps(other),extra_ground=json.dumps(extra_ground),hash=state_hash)

BASE=[T/'p201/run/release/traces/2016010_P20.npz',T/'p201/run/release/movie.npz']
def load(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)
def get(path,dst):
    a=load(path)
    key=digest(path)
    if dst.exists():
        f=load(dst)
        if str(f['source'])==key and str(f['script'])==digest(Path(__file__)):return a,f
    f=replay(a)
    f.update(source=key,script=digest(Path(__file__)))
    dst.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dst,**f)
    return a,f
if __name__=='__main__':
    for path in BASE:
        a,f=get(path,O/'baseline'/path.name)
        print(path.name, f['weight'],f['other'],f['extra_ground'])
