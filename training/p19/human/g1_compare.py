"""Compute the same kinematic quantities from a saved G1 rollout. Does not step physics."""
from pathlib import Path
import numpy as np
import json
try:from .gait_reference import common,norm,align,intervals,sm,HERE,GRID,PHASE,TAU
except ImportError:from gait_reference import common,norm,align,intervals,sm,HERE,GRID,PHASE,TAU

def from_g1(model,qpos,hz=50.,floor_z=0.):
    """Return (feature dict, mean leg length in m, body pivots). Flat terrain only."""
    import mujoco as mj
    m=model;d=mj.MjData(m)
    if qpos.shape[1]!=m.nq or m.nq!=36:raise ValueError('Expected free-base 29-joint G1 qpos')
    # Hip roll / ankle roll pivots follow the existing P1.8 diagram convention.
    piv={0:m.body('pelvis').id,9:m.body('torso_link').id}
    pads=[];feet=[]
    for i,side in enumerate(['left','right']):
        for j,suffix in enumerate(('hip_roll','knee','ankle_roll','shoulder_pitch','elbow','wrist_yaw')):
            piv[(1+4*i+j if j<3 else 11+3*i+j-3)]=m.body(side+'_'+suffix+'_link').id
        body=piv[3+4*i]
        gids=np.flatnonzero((m.geom_bodyid==body)&(m.geom_type==int(mj.mjtGeom.mjGEOM_SPHERE)))
        assert len(gids)==4
        pos=m.geom_pos[gids].copy()
        assert np.ptp(m.geom_size[gids,0])<1e-9
        front=pos[pos[:,0]>0].mean(0);back=pos[pos[:,0]<0].mean(0)
        pads.append((body,front,back,float(m.geom_size[gids[0],0])))
        feet.append(np.empty((len(qpos),2,3)))
    w=np.zeros((len(qpos),17,3));yaw=np.zeros(len(w))
    ids=list(piv.keys());bodies=list(piv.values())
    for t,q in enumerate(qpos):
        d.qpos[:]=q
        mj.mj_kinematics(m,d)
        w[t,ids]=d.xpos[bodies]
        M=d.xmat[piv[0]].reshape(3,3)
        yaw[t]=np.arctan2(M[1,0],M[0,0])
        for i,(body,front,back,r) in enumerate(pads):
            R=d.xmat[body].reshape(3,3)
            feet[i][t]=d.xpos[body]+np.array([front,back])@R.T
            feet[i][t,:,2]-=r
            w[t,4+4*i]=feet[i][t,0]
    geom=[(w[:,i*4+3],foot[:,0],foot[:,1],floor_z,{}) for i,foot in enumerate(feet)]
    signals,L=common(w,hz,np.unwrap(yaw),*geom)
    return signals,L,w

def markers(gap_L,hz,active):
    """Positive means L leads. Use a measured separation peak, no policy oscillator."""
    v=sm(gap_L,hz,.04)
    n=max(2,round(.072*hz))
    events=[]
    for i in range(n,len(v)-n):
        sign=1 if v[i]>0 else -1
        if not active[i] or abs(v[i])<.06:continue
        if np.argmax(sign*v[i-n:i+n+1])!=n:continue
        if events and events[-1][1]==sign:
            if abs(v[i])>abs(v[events[-1][0]]):events[-1]=(i,sign)
        else:events.append((i,sign))
    return [tri for tri in intervals(events) if active[tri[0]:tri[-1]+1].all()
        and all(.13<=a<=.92 for a in np.diff(tri)/hz)]
def measured_cycles(model,qpos,hz,active):
    d,L,w=from_g1(model,qpos,hz)
    tri=markers(d['ankle_gap_x_L'],hz,active)
    if not tri:raise ValueError('No complete gait cycle in requested interval')
    all_rows=[align(d,x) for x in tri]
    mean={k:np.mean([r[k] for r in all_rows],axis=0) for k in d}
    z=norm(w[:,1]-w[:,2])+norm(w[:,2]-w[:,3])
    cycles=[]
    for a,b,c in tri:
        seconds=(c-a)/hz
        dist=norm(w[c,0,:2]-w[a,0,:2])
        cycles.append(dict(landmarks=[a,b,c],stride_s=seconds,step_rate_spm=120/seconds,
            advance_per_step_m=dist/2,advance_per_step_L=dist/2/L,net_speed_mps=dist/seconds,
            root_mid_y_pp_m=np.ptp(d['root_mid_y_m'][a:c]),root_mid_y_pp_L=np.ptp(d['root_mid_y_L'][a:c])))
    summary={k:float(np.median([c[k] for c in cycles])) for k in cycles[0] if k!='landmarks'}
    summary.update(leg_m=L,leg_range_m=[float(z.min()),float(z.max())],intervals=cycles)
    return mean,summary
def example():
    import sys
    sys.path.insert(0,str(HERE.parents[1]))
    from g1_env import G1Env
    model=G1Env().model
    out={}
    for name in ('p17e','actor18'):
        file=HERE.parents[1]/'p18/run/eval/traces'/f'1790006_{name}.npz'
        with np.load(file) as z:
            moving=z['cmd'][:,0]>.1
            moving[:55]=False
            hz=1/np.median(np.diff(z['time']))
            d,rec=measured_cycles(model,z['qpos'],hz,moving)
        rec['trace']=file.name
        rec['max_to_min']={k:float(np.ptp(d[k])) for k in d}
        rec['peak_phase']={k:float(PHASE[d[k].argmax()]) for k in d}
        rec['mean']={k:float(d[k].mean()) for k in d}
        rec['fundamental']={}
        for k,y in d.items():
            a=2.*np.mean(y*np.cos(TAU*PHASE))
            b=2.*np.mean(y*np.sin(TAU*PHASE))
            rec['fundamental'][k]=dict(amplitude=np.hypot(a,b),peak_phase=np.arctan2(b,a)/TAU%1.)
        out[name]=rec
        print(name, {k:round(v,5) for k,v in rec.items() if type(v)==float})
        print('phase of largest leftward transfer',rec['peak_phase']['root_mid_y_L'])
    (HERE/'g1_example.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':example()
