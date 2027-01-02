"""Shared P1.8 replay metadata. The target is an FK illustration, never a simulated pose."""
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'p17e'),str(HERE.parent/'p17'),str(HERE.parent/'p16'),str(HERE.parent)]
from g1_env import G1Env

BONES=[(0,1),(1,2),(3,7),(11,15),(1,3),(1,7),(0,11),(0,15)]
for i in (3,7,11,15):
    BONES.extend([(i,i+1),(i+1,i+2),(i+2,i+3)])

def pivots(m,d,base,goal):
    """Return pelvis, chest, head, two arm chains and two leg chains in world coordinates."""
    nodes=np.zeros((len(base),19,3))
    body=lambda name:m.body(name).id
    torso=body('torso_link')
    head=m.geom_pos[np.flatnonzero((m.geom_dataid==m.mesh('head_link').id)&(m.geom_group==2))[0]]
    limb=[]
    for chain in (('shoulder_pitch','elbow','wrist_yaw'),('hip_roll','knee','ankle_roll')):
        for side in ('left','right'):
            limb.append([body(side+'_'+joint+'_link') for joint in chain])
    for i,state in enumerate(base):
        d.qpos[:7]=state[:7]
        d.qpos[7:]=goal[i]
        mj.mj_kinematics(m,d)
        p=nodes[i]
        p[0]=state[:3]
        p[1]=.5*(d.xpos[limb[0][0]]+d.xpos[limb[1][0]])
        p[2]=d.xpos[torso]+d.xmat[torso].reshape(3,3)@head
        for j,ids in enumerate(limb):
            k=3+4*j
            p[k:k+3]=d.xpos[ids]
            vec=[.081,0.,0.] if j<2 else [.111,0.,-.032]
            p[k+3]=p[k+2]+d.xmat[ids[-1]].reshape(3,3)@vec
    return nodes

def memory(root,case,m,d):
    # Quantities shown for the old/new comparison are always the measured G1 poses.
    seq=[]
    for j,row in enumerate(case['tracks']):
        with np.load(root/row['path'],allow_pickle=False) as z:
            q=z['qpos']
            spec=json.loads(str(z['scenario']))
            cue=z['cue']
            target=z['mimic_target']
            cmd=z['cmd']
            if not (target.shape==(len(q),29) and np.isfinite(target).all()):
                raise ValueError('Expected a 29-angle retargeted goal for every measured tick')
            if not (cue.shape in ((len(q),),(spec['n']+1,)) and np.array_equal(cue,cue.astype(int))):
                raise ValueError('Expected one cue label for every measured tick')
            if 'cues' in spec:
                plan=np.zeros(spec['n']+1,int)
                for a,b,tag in spec['cues']:plan[a:b]=tag
                if not np.array_equal(plan[:len(cue)],cue):
                    raise ValueError('The saved cues do not match the experiment plan')
            seq.append(dict(cue=cue.astype(int),angles=np.rad2deg(q[:,[19,22,29]]),cmd=cmd))
            if j==1:
                points=pivots(m,d,q,target)
    common=min(len(t['cue']) for t in seq)
    if len(seq)!=2 or not np.array_equal(seq[0]['cue'][:common],seq[1]['cue'][:common]):
        raise ValueError('A pair must share its action schedule')
    cmd=max((a['cmd'] for a in seq),key=len)
    raw=max((a['cue'] for a in seq),key=len)[:len(cmd)]
    names=case.get('cue_names',[])
    phases=[]
    for i,(v,w) in enumerate(cmd):
        k=int(raw[i])
        if k:
            phase=names[k] if 0<=k<len(names) else f'动作 {k}'
        elif abs(v)+abs(w)<.0001:phase='准备' if i<spec.get('a',1) else '停步'
        elif abs(w)>.01:phase='左转' if w>0 else '右转'
        else:phase='直行' if v>=0 else '后退'
        if not phases or phases[-1][2]!=phase:phases.append([i,i+1,str(phase)])
        else:phases[-1][1]=i+1
    return phases,[r['angles'] for r in seq],points
