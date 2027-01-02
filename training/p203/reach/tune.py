"""Evaluate actuator-only branch by wrapping P202 driving loop in process-local namespace."""
from pathlib import Path
import sys,inspect
O203=Path(__file__).resolve().parent
if str(O203) in sys.path:sys.path.remove(str(O203))
sys.path[:0]=[str(O203.parents[1]/'p202'),str(O203.parents[1])]
from hold202 import *
from p203.reach.control import Reach
import motor202
from p203.reach.transition import ContinuousEarly
def trial(args):
    c,idx,params,stage=args
    env=dict(vars(motor202));env.update(Reach=Reach,reach_p=params)
    class Trunk(Hold):gain=1.10
    env.update(Terminal=Trunk)
    if stage=='fix':env.update(Early=ContinuousEarly)
    src=inspect.getsource(motor202.episode202).replace('    mode=case', '    reach=Reach(m,d,feet,reach_p)\n    mode=case').replace('        d.ctrl[:]=np.clip','        ac=reach.act(d,ac,phase,eta,mon,com[-1])\n        d.ctrl[:]=np.clip')
    exec(src+'\n'+inspect.getsource(motor202.drive),env)
    path=O203/f'{stage}_{c["seed"]}_{idx}.npz'
    r=corrected(c,1.10,dest=path) if params is None else env['drive'](c,np.load(Q/'selected.npz')['params'],variant='reach',dest=path)
    with np.load(path) as a:
        t=a['time'];phase=a['phase'];q=a['qpos'];com=a['com'];ft=a['feet']
        m,d,*_=load_world(c)
        idxB=m.body('torso_link').id;pitch=[];yaw=[];toe=[]
        for qi,ci,fi in zip(q,com,ft):
            d.qpos[:]=qi;mj.mj_kinematics(m,d)
            R=d.xmat[idxB].reshape(3,3)
            pitch.append(np.rad2deg(np.arcsin(-R[2,0])))
            yaw.append(np.rad2deg(np.arctan2(R[1,0],R[0,0])))
            toe.append(100*(fi[:,:,0].max()-ci[0]))
        pitch=np.asarray(pitch);yaw=np.asarray(yaw);toe=np.asarray(toe)
        work=np.isin(phase,['door','lever'])
        if work.any():
            m=dict(peak_deg=pitch[work].max(),rot_deg=yaw[work].max(),toe_cm=toe[work].min(),end_pitch=pitch[-1],
                    shift=100*(com[work,0].max()-com[-25:,0].mean()),dual=a['contact'][work].any(2).all(1).mean(),trunk_pitch=np.rad2deg(q[work,21].max()))
            for stage0 in ('door','lever'):
                mask=phase==stage0
                if mask.any():m[stage0+'_deg']=pitch[mask].max()
            # Separate a purposeful transfer from passive settling.
            arm=np.isin(phase,['lift','door','clear','lever','release','lower'])
            wrist=a['wrists'][:,1,0]-q[:,0]
            bend=np.gradient(np.deg2rad(pitch),.02)
            speed=np.gradient(wrist,.02)
            v=a['qvel'][:,6:35]
            def filt(x):
                y=np.pad(x,((3,3),(0,0)),mode='edge')
                y=np.vstack([np.zeros((1,x.shape[1])),y]).cumsum(0)
                return (y[7:]-y[:-7])/7
            jerk=np.diff(filt(filt(v)),n=2,axis=0)/.0004
            m.update(
                align=float(np.corrcoef(wrist[arm],pitch[arm])[0,1]),
                vel_align=float(np.corrcoef(speed[arm],bend[arm])[0,1]),
                peak_trunk_dps=np.max(np.abs(np.rad2deg(bend[arm]))),
                whole_jerk=float(np.sqrt(np.mean(jerk[arm[1:-1]]**2))),
                right_jerk=float(np.sqrt(np.mean(jerk[arm[1:-1],22:]**2))),
                retract_cm=100*(com[phase=='lever',0].max()-com[-25:,0].mean()) if (phase=='lever').any() else None,
                initial_cm=100*(com[work,0].max()-com[phase=='lift',0].min()),
                relative_shift=100*((com[:,0]-ft[:,:,:,0].mean((1,2)))[work].max()-(com[:,0]-ft[:,:,:,0].mean((1,2)))[-25:].mean()),
                retraction_deg=pitch[work].max()-pitch[-25:].mean(),
                unplanned=float(np.max(np.abs(np.diff(q[arm][:,19:22],axis=0)))) )
            r.update(m)
    return dict(idx=idx,opt=params,**r)
def run(stage):
    s=read(RUN/'cases.json')
    options=[None,dict(pitch=.155,yaw=.130),dict(pitch=.18,yaw=.09,ankle=.012)]
    cases=s['tune']
    if stage=='fix':options=options[1:]
    if stage=='dev':
        cases=s['train'][:2]
        options=[dict(pitch=0,yaw=0,knee=0,roll=0,force=0,ankle=0),{},*options[1:],dict(pitch=.142,ankle=-.009),dict(pitch=.100,yaw=.05,ankle=.015)]
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(trial,[(c,i,p,stage) for c in cases for i,p in enumerate(options)]):
            rows.append(r)
            print(r['seed'],r['idx'],r['success'],r['fall'],np.round([r.get(k,-9) for k in ('door_deg','lever_deg','rot_deg','shift','toe_cm','end_pitch','dual','door_peak_N','lever_peak_N','extra_impact_N','slip_mm')],3),flush=True)
            put(O203/(stage+'.json'),rows)
if __name__=='__main__':run('tune')
