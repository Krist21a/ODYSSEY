"""P1.12 keeps the three preceding releases immutable. All trials use the same XML."""
import sys
from pathlib import Path
HERE12=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE12.parent/'p111'))
from core111 import *
from release111 import Controller as Old, FixedArms,Plain
from adaptive111 import scenarios
from eval111 import seal as seal111
from contextlib import contextmanager
from collections import Counter
sys.path.insert(0,str(HERE12))
STORE=HERE12/'run'
E12=STORE/'eval'
FAMS=('p110','p111','p112')

def hz(dq):
    a,b,c,d=dq[3:7]
    h=math.atan2(2*(a*d+b*c),1-2*(c*c+d*d))
    return math.cos(h),math.sin(h)

@lru_cache(maxsize=1)
def arena():
    m=nominal().model
    return m,mj.MjData(m),np.empty((3,m.nv))
def centroid(q,u,matrix=False):
    m,d,A=arena()
    d.qpos[:]=q;d.qvel[:]=u
    mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
    if matrix:
        mj.mj_angmomMat(m,d,A,1)
        return A@u,A
    mj.mj_comVel(m,d);mj.mj_subtreeVel(m,d)
    return d.subtree_angmom[1].copy()
def momentum_trace(r):
    return np.asarray([centroid(q,u) for q,u in zip(r.q,r.u)])
def local_h(h,q):
    co,si=hz(q)
    return np.array([co*h[0]+si*h[1],co*h[1]-si*h[0],h[2]])
def features(phase,v,w,speed):
    # Harmonics of the last controller phase, command and smoothed command history only.
    y=[1.]
    for j in range(1,5):y.extend([math.cos(j*phase),math.sin(j*phase)])
    return np.outer([1.,v/.22,w/.22,speed/.22],y).ravel()
def reference_at(r):
    speed=0.;xx=[]
    for i in range(r.n+1):
        v,w=r.cmd[i]
        speed+=.115*(v-speed)
        xx.append(features(r.phase[i],v,w,speed))
    return np.asarray(xx)

@contextmanager
def ground(spec):
    # Plane rotation and start clearance match P1.11 stress111, never exposed to the policy.
    incline=spec.get('slope',0.)
    g=environment(spec['terrain'])
    if not incline:
        yield g
        return
    assert spec['terrain']=='flat'
    m=g.model;d=g.data;idx=g._floor
    quat=m.geom_quat[idx].copy();flag=int(m.geom_sameframe[idx]);reset=g.reset
    tilt=math.radians(incline)
    normal=np.array([-math.sin(tilt),0.,math.cos(tilt)])
    m.geom_quat[idx]=[math.cos(.5*tilt),0.,-math.sin(.5*tilt),0.]
    m.geom_sameframe[idx]=0
    # The horizontal plane's compiled BVH incorrectly culls uphill contacts.
    # No model BVH shortcuts on a rotated plane; preserve collision/solver settings.
    flags=m.opt.disableflags
    m.opt.disableflags=flags|int(mj.mjtDisableBit.mjDSBL_MIDPHASE)
    def adjust(seed,push=False):
        state=reset(seed,push)
        np.testing.assert_allclose(d.geom_xmat[idx].reshape(3,3)[:,2],normal,atol=1e-9)
        clearance=(d.geom_xpos[g._feet]@normal-.005).min()
        d.qpos[2]+=(.00004-clearance)/normal[2]
        mj.mj_forward(m,d)
        assert abs((d.geom_xpos[g._feet]@normal-.005).min()-.00004)<1.e-6
        return state
    g.reset=adjust
    try:yield g
    finally:
        del g.reset
        m.opt.disableflags=flags
        m.geom_quat[idx]=quat;m.geom_sameframe[idx]=flag

def announcement(cues,i,horizon=12):
    old=int(cues[i])
    for j in range(i+1,min(i+horizon+1,len(cues))):
        if cues[j]!=old:return int(cues[j]),j-i
    return None
