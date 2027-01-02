"""Bounded gesture preview for the existing P1.8 actor nested in P1.11.
No future observations, contacts, speed commands or disturbances enter this module.
"""
import math
import numpy as np
DT=.020
HORIZON=12
# Preparation ticks, extra fade, preview multiplier, phase lead, filter delta, velocity retention.
DEFAULT=(7,.012,1.67,1.5,-.003,.88)
def event(cues,i):
    """Only the nearest scheduled gesture change within the next 12 user-command ticks."""
    for k in range(i+1,min(i+1+HORIZON,len(cues))):
        if cues[k]!=cues[i]:return int(cues[k]),k-i
    return None
class Transition:
    def __init__(self,actor,p=None):
        self.source=actor
        self.base=actor.base
        self.phase=actor.phase
        self.config=tuple(DEFAULT if p is None else p)
        self.notice=None
        self.pending=0
        self.events=0
        self.starts=0
        self.previous=actor.blend.copy()
        self.left=0
    def __getattr__(self,name):
        return getattr(object.__getattribute__(self,'source'),name)
    def announce(self,next_cue,ticks):
        if int(next_cue)!=next_cue or not 0<=next_cue<=7:raise ValueError('cue must be 0..7')
        if int(ticks)!=ticks or not 1<=ticks<=HORIZON:raise ValueError('notice must be 1..12 ticks')
        self.notice=int(next_cue),int(ticks)
    def cancel(self):
        self.notice=None
    def act(self,e,v=0.,w=0.,cue=0):
        a=self.source
        budget,extra,scale,advance,beta=self.config[:5]
        carry=self.config[5] if len(self.config)>5 else 0.
        notice=self.notice;choice=cue;lead=0
        if notice is not None:
            target,ticks=notice
            self.notice=(target,ticks-1) if ticks>1 else None
            if ticks<=budget and target!=cue:
                choice=target;lead=ticks
        # Reuse the actor's quintic interpolator and velocity-aware COM observer.
        # Preparation starts early, while playback of the gesture itself remains
        # on the user clock. Interruptions always restart from the current blend.
        new=a.cue!=choice
        if new:
            self.pending=lead
            self.events+=1
            self.starts+=int(lead>0)
            if carry:
                self.anchor=a.blend.copy()
                self.velocity=carry*np.clip(a.blend-self.previous,-.058,.058)
                self.left=12
        if carry:
            self.previous[:]=a.blend
            if self.left>0:
                # Damped continuation of the interrupted pose's bounded velocity.
                # The extra displacement and its first two derivatives vanish at 12 ticks.
                j=13-self.left
                delta=j*(1.-(j/12.)**2)**3
                ref=self.anchor+delta*self.velocity
                if new:a.blend=ref
                else:a.prev=ref
                self.left-=1
        if not new and not choice and a.amount==0. and a.hold[1]<1.e-12:
            y=a.act(e,v,w,choice)
        else:
            rate,fade,alpha=a.p[1:4]
            a.p[2]=fade+extra+scale*DT*self.pending
            a.p[3]=alpha+beta
            if self.pending and not new and a.elapsed>0:
                delayed=max(0.,a.elapsed-DT*max(0.,self.pending-advance))
                a.p[1]=rate*(delayed/a.elapsed)
            try:y=a.act(e,v,w,choice)
            finally:a.p[1],a.p[2],a.p[3]=rate,fade,alpha
        self.phase=a.phase
        return y
def wrist_error_cm(r,frames=None):
    """Mean wrist-center error in the measured pelvis frame, in cm over both wrists.
    The default is all nonzero user-gesture frames. FK is offline and independent
    of the controller, using a private data object and a shared, read-only G1 model.
    """
    import mujoco as mj
    from g1_env import _template
    from actor18 import STAND
    idx=np.flatnonzero(r.cues>0) if frames is None else np.asarray(frames,dtype=int)
    if not len(idx):return None
    m=_template();d=mj.MjData(m)
    pelvis=m.body('pelvis').id
    hands=[m.body(side+'_wrist_yaw_link').id for side in ('left','right')]
    errors=np.empty((len(idx),2))
    for j,k in enumerate(idx):
        d.qpos[:]=r.q[k]
        mj.mj_kinematics(m,d)
        center=d.xpos[pelvis].copy();axes=d.xmat[pelvis].reshape(3,3).copy()
        measured=(d.xpos[hands]-center)@axes
        d.qpos[19:]=STAND[12:]+r.human[k]
        mj.mj_kinematics(m,d)
        target=(d.xpos[hands]-center)@axes
        errors[j]=np.linalg.norm(measured-target,axis=1)
    return float(100.*errors.mean())
def metrics(r):
    """Physical motion through [-0.24,+0.70]s at each user cue switch, including release."""
    out=dict(blend_arm_jerk=None,blend_arm_rate=None,blend_arm_accel=None,blend_trunk_jerk=None,
             blend_cmd_jerk=None,blend_count=0,blend_peak_dps=None,blend_arm_rms_deg=None,
             blend_gain=None,blend_span_deg=None,blend_wrist_cm=None)
    changes=np.flatnonzero(np.diff(r.cues)!=0)+1
    if not len(changes) or r.n<3:return out
    use=np.zeros(r.n+1,bool)
    for i in changes:use[max(3,i-HORIZON):i+36]=True
    ix=np.flatnonzero(use)
    if len(ix)<2:return out
    u=r.u[:,21:]
    def rms(a):return float(np.sqrt(np.mean(a*a)))
    out.update(blend_count=int(len(changes)),
        blend_arm_rate=rms(u[ix]),
        blend_peak_dps=math.degrees(float(np.percentile(np.abs(u[ix]),99.5))),
        blend_arm_accel=rms(np.diff(u,axis=0)[ix-1]/DT),
        blend_arm_jerk=rms(np.diff(u,n=2,axis=0)[ix-2]/(DT*DT)),
        blend_trunk_jerk=rms(np.diff(r.u[:,18:21],n=2,axis=0)[ix-2]/(DT*DT)),
        blend_cmd_jerk=rms(np.diff(r.ctrl[:,15:],n=3,axis=0)[ix-3]/(DT**3)))
    # Use only nonzero gesture frames when comparing to the common imitation target.
    hand=ix[r.cues[ix]!=0]
    if len(hand):
        from actor18 import STAND
        out['blend_wrist_cm']=wrist_error_cm(r,hand)
        y=r.q[hand,22:]-STAND[15:]
        z=r.human[hand,3:]
        out['blend_arm_rms_deg']=math.degrees(rms(y-z))
        y=y-y.mean(0);z=z-z.mean(0)
        out['blend_span_deg']=math.degrees(rms(y))
        if rms(z)>math.radians(2.):
            out['blend_gain']=float(np.sum(y*z)/np.sum(z*z))
    return out
