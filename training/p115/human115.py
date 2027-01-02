"""Five-harmonic, bilateral CMU trajectory filter. No force data in the source BVH."""
import numpy as np, json, sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'p19'))
from human.gait_reference import clip,human_foot,intervals,describe_cycle,align,symmetrize,design,PHASE,unit,norm,signed_vel,TAU
def joint_signals(z,d):
    w=z['world'];yaw=z['yaw']
    for tag,k in [('L',11),('R',14)]:
        arm=w[:,k+1]-w[:,k];fore=w[:,k+2]-w[:,k+1]
        d[tag+'_shoulder_swing_rad']=np.arctan2(arm[:,0]*np.cos(yaw)+arm[:,1]*np.sin(yaw),-arm[:,2])
        d[tag+'_elbow_flex_rad']=np.arccos(np.clip((unit(arm)*unit(fore)).sum(-1),-1.,1.))
    return d
def aligned(name):
    z,d,doc=clip(name); hz=float(z['fps']);leg=doc['leg_m']
    assert hz==120 and leg>.70 and leg<1.1
    joint_signals(z,d)
    rows=[];info=[]
    for side,k in [('L',3),('R',7)]:
        P,f,h,g,_=human_foot(z,k)
        height=np.minimum(f[:,2],h[:,2])-g
        vel=np.minimum(norm(signed_vel(f[:,:2],hz)),norm(signed_vel(h[:,:2],hz)))
        d[side+'_contact']=((height<.04*leg)&(vel<.34)).astype(float)
    for tri in intervals(z['extrema']):
        a,b,c=tri;info.append(describe_cycle(z,d,leg,tri))
        info[-1]['double_support_kinematic']=float((d['L_contact'][a:c]*d['R_contact'][a:c]).mean())
        rows.append(align(d,tri))
    doc['cycles']=info
    return rows,doc
def reference(names):
    clips=[];aligned_rows=[]
    for n in names:
        rows,doc=aligned(n);aligned_rows+=rows;clips.append(doc)
    signals=symmetrize({k:np.mean([r[k] for r in aligned_rows],axis=0) for k in aligned_rows[0]})
    H=design(PHASE,5)
    ref={k:H@np.linalg.lstsq(H,v,rcond=None)[0] for k,v in signals.items()}
    single=[c for item in clips for c in item['cycles']]
    medians={k:float(np.median([c[k] for c in single])) for k in single[0] if k!='landmarks'}
    return ref,dict(clips=clips,cycle_medians=medians)
def build():
    ref,meta=reference(['07_04','07_05'])
    # Scale leg effort by observed leg length. Rigid-foot G1 cannot reproduce the full toe-off.
    wave=[];dirs=[('L',1),('R',-1)]
    for side,d in dirs:
        knee=ref[side+'_knee_rad']
        w=ref[side+'_contact']
        stance=np.clip((w-.05)/.75,0,1)
        foot=np.clip(ref[side+'_foot_pitch_rad'],-.65,.4)*(1.-stance)
        arm=ref[side+'_shoulder_swing_rad'];elbow=ref[side+'_elbow_flex_rad']
        hip=ref['hip_yaw_rad']
        wave+=[np.clip(knee-.36,-.22,.82)*(1.-.67*stance),foot,
               -(arm-arm.mean()),-(elbow-elbow.mean()),-hip]
    wave+=[ref['shoulder_hip_yaw_rad'],ref['root_mid_y_L'],ref['hip_tilt_rad']]
    path=D/'run';path.mkdir(exist_ok=True)
    np.savez_compressed(path/'teacher.npz',wave=np.stack(wave,axis=1),**ref)
    meta['split']=dict(train=['07_04','07_05'],heldout=['08_04'])
    (path/'teacher.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(meta['cycle_medians'],np.round(np.ptp(wave,axis=1),4))
if __name__=='__main__':build()
