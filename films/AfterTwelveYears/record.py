from layout import *
import mujoco as mj,shutil
sys.path.insert(0,str(T/'p213'))
from run213 import config
STEM='Balance_2188005_5.15_49_-22'
START=940
N=740
def record():
    src=F/'take.npz'
    if not src.exists():shutil.copyfile(F/'docking'/(STEM+'.npz'),src)
    z=np.load(src);c=json.loads(str(z['scenario']));r=json.loads(str(z['result']))
    m,d,mon,feet,x,y=config(c);anchor=np.array([x,y,0.])
    ctr=z['ctrl2'];q=z['qpos'];v=z['qvel'];meta=read(F/'layout.json')
    links=meta['links'];idx=[m.body(k[0]).id for k in links];offset=np.array([k[4] for k in links])
    gs=[m.geom(k['name']).id for k in meta['scene']]
    rig=[];states=[];vel=[];signal=[];data=[];events=[];times=[]
    last=np.array([0.,0.]);was=np.zeros(2,bool);off=np.zeros(2,int);wrench=np.zeros(6)
    lookup={int(g):j for j,foot in enumerate(feet) for g in foot}
    floor=m.geom('floor').id;err=np.zeros(2);penetration=0.;limb=[];others=[];minz=0.
    for k in range(START+N*20):
        if k:
            d.ctrl[:]=ctr[min(k,len(ctr)-1)]
            mj.mj_step(m,d);mon.step(d)
        load=np.zeros(2)
        for j,ct in enumerate(d.contact):
            a,b=ct.geom
            if a in gs or b in gs:
                penetration=min(penetration,ct.dist)
                other=a if b in gs else b
                if other not in gs:others.append(m.body(m.geom_bodyid[other]).name)
            g=int(a if b==floor else b if a==floor else -1)
            if g in lookup and ct.efc_address>=0:
                mj.mj_contactForce(m,d,j,wrench);load[lookup[g]]+=wrench[0]
        if k%10==0 and k<len(ctr):
            err=np.maximum(err,[np.max(abs(d.qpos-q[k//10])),np.max(abs(d.qvel-v[k//10]))])
        minz=min(minz,float(np.min(d.geom_xpos[feet,2]-m.geom_size[feet,0])))
        for j in (0,1):
            if load[j]<8:off[j]+=1
            else:
                if off[j]>38 and k>=START:
                    events.append(dict(t=(k-START)/500,foot=j,xy=(d.geom_xpos[feet[j]].mean(0)-anchor)[:2],sample=k))
                off[j]=0
        if k<START:continue
        data.append([*load,mon.fd,mon.fl,mon.door,mon.lever,mon.power])
        if (k-START)%20:continue
        mj.mj_fwdPosition(m,d)
        a=np.zeros((len(idx)+len(gs),7))
        a[:35,:3]=d.xpos[idx]+np.einsum('nij,nj->ni',d.xmat[idx].reshape(-1,3,3),offset)-anchor
        a[:35,3:]=d.xquat[idx];a[35:,:3]=d.geom_xpos[gs]-anchor
        for h,g in enumerate(gs):mj.mju_mat2Quat(a[h+35,3:],d.geom_xmat[g])
        rig.append(a);states.append(d.qpos.copy());vel.append(d.qvel.copy());signal.append(bool(mon.power));times.append(k)
        assert d.qpos[2]>.58 and not d.warning.number.any() and not d.xfrc_applied.any() and not d.qfrc_applied.any()
    assert max(err)<1e-8 and r['safe_success'] and mon.power and abs(mon.t_on-r['power_t'])<1.e-8
    assert np.linalg.norm(np.array(vel)[-25:,:2],axis=1).max()<.085
    photos=[];pos=np.array(states)[:,:3]-anchor
    for i in range(N):
        # Translate the dolly at mean walking speed only. No camera bounce from the gait.
        row=cam(i,pos[0,0]+i/79*(pos[79,0]-pos[0,0]))
        row['step']=times[i];row['power']=signal[i]
        photos.append(row)
    at=int(np.argmax(signal));assert at==math.ceil((mon.t_on-START*.002)*25)
    ev=[dict(a,film_s=a['t']-START*.002) for a in mon.events]
    metrics=dict(qv_max=err,foot_depth_mm=-minz*1000,fixture_depth_mm=-penetration*1000,other_bodies=sorted(set(others)),max_door_N=float(np.max(np.array(data)[:,2])),max_lever_N=mon.peak_l,impulse_Ns=r['impulse'],source=r,case=c)
    save(F/'plan.json',dict(fps=25,n=N,start=START,frames=photos,origin=meta['origin'],cabinet=anchor,power_frame=at,wipe=[420,437,515,532],events=ev,steps=events,metrics=metrics,source=sha(src),weights=sha(T/'p208/run/Balance.npz'),credit='P208 Balance + P213, 2188005, repeated through the servo sequence at 500 Hz.'))
    np.savez_compressed(F/'rig.npz',poses=rig,power=signal,device=data,qpos=states,qvel=vel,step=times)
    print(at,len(events),err,metrics['fixture_depth_mm'],metrics['other_bodies'],r['duration'],ev)
if __name__=='__main__':record()
