"""Register by left/right stance event and compare 1st harmonics with the intake clip."""
import json
from style208 import *

def fit(p,z):
    X=np.column_stack([np.sin(p),np.cos(p),np.ones_like(p)])
    ab=np.linalg.lstsq(X,z,rcond=None)[0][:2]
    # Jointly fit drift and harmonics for the two absolute lateral coordinates.
    ab[:,10:12]=np.linalg.lstsq(np.column_stack([X,np.linspace(-1.,1.,len(p))]),z[:,10:12],rcond=None)[0][:2]
    return np.stack([*ab,np.hypot(*ab),np.degrees(np.arctan2(ab[1],ab[0]))],axis=-1)

def world(root,feet,com,wrists):
    # Global +Y left. Remove the constant travel direction and lateral drift.
    a,x,y,z=root[:,3:7].T
    return np.column_stack([root[:,1],com[:,1],com[:,1]-feet[:,:,:,1].mean((1,2)),
        np.arcsin(2*(a*x+y*z)),np.arctan2(2*(a*z+x*y),1-2*(y*y+z*z)),
        feet[:,0,:,0].mean(1)-feet[:,1,:,0].mean(1),wrists[:,1,0]-wrists[:,0,0]])

def gap():
    src=D.parent/'run'/'first.npz'
    with np.load(src) as a:
        info=json.loads(str(a['result']));c=json.loads(str(a['scenario']))
        assert not c['right'] and info['family']=='match0'
        ids=np.where((a['time']>=2.1)&(a['time']<info['approach_done']-1.6))[0]
        q=a['qpos'][ids,7:36]
        contacts=a['contact'].any(axis=2)
        p=a['clock'][ids-2,0]
        strikes=[]
        for j in (0,1):
            for t in np.flatnonzero(contacts[ids,j]&~contacts[ids-1,j]):
                if contacts[ids[t]-4:ids[t],j].any() or not contacts[ids[t]+1,j]:continue
                strikes.append((p[t]/(2*np.pi)-.5*j)%1)
        delta=np.angle(np.mean(np.exp(2j*np.pi*np.array(strikes))))/(2*np.pi)
        world_obs=world(a['qpos'][ids,:7],a['feet'][ids],a['com'][ids],a['wrists'][ids])
    with np.load(D/'cycles.npz') as z:r=descriptor(z['q'].mean(0))
    with np.load(D.parents[1]/'p207'/'teacher'/'gait.npz') as z:
        world_target=world(z['root'],z['feet'],z['com'],z['wrist'])
    x=descriptor(q)
    base=(np.arange(len(r))/len(r)+delta)*2*np.pi
    sim=fit(p,np.column_stack([x,world_obs]))
    ref=fit(base,np.column_stack([r,world_target]))
    keys=['leg_spread','knee_diff','ankle_pitch_diff','hip_roll_avg','ankle_roll_avg','waist_yaw',
        'waist_roll','hip_yaw_avg','shoulder_diff','elbow_diff','root_y_m','com_y_m','com_wrt_feet_y_m',
        'root_roll','root_yaw','foot_spread_m','wrist_diff_m']
    result=dict(seed=info['seed'],time_range_s=(ids[[0,-1]]*.02).tolist(),n_strikes=len(strikes),
                phase_at_touchdown=delta,slow_frequency_hz=np.mean(np.diff(p))/(2*np.pi*.02),
                style=float(Style().score(q)[17:].mean()),features={})
    reg=np.array([np.interp((p/(2*np.pi)-delta)%1,np.arange(len(r))/len(r),v,period=1) for v in r.T]).T
    scale=np.load(D/'weights.npz')['scale'][:10]
    for i,key in enumerate(keys):
        diff=(sim[i,3]-ref[i,3]+180)%360-180
        row=dict(sim=sim[i].tolist(),target=ref[i].tolist(),delta_angle_deg=float(diff))
        if i<10:
            row['norm_rmse']=float(np.sqrt(np.mean((x[:,i]-reg[:,i])**2))/scale[i])
        result['features'][key]=row
        print('%24s'%key,np.round(sim[i],4),np.round(ref[i],4),round(diff,1),round(row.get('norm_rmse',0),2))
    print({k:v for k,v in result.items() if k!='features'})
    (D/'gap.json').write_text(json.dumps(result,indent=2),encoding='utf8')

if __name__=='__main__':gap()
