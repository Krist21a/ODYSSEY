"""Replay geometry only. Validate saved momentum via MuJoCo forward kinematics,
use each contact sphere's actual XY location for its vertical terrain clearance.
"""
from functools import lru_cache
import math
import numpy as np
import mujoco as mj
from PIL import ImageDraw
from g1_env import G1Env
from film_stage import Studio as OldStudio, DOT
from cinema_stage import Stage, BOX, CYLINDER, EYE, height

def ground(t,x,y):
    return math.tan(math.radians(t['s'].get('slope',0.)))*x+height(t['solids'],x,y)

@lru_cache(maxsize=1)
def verifier():
    g=G1Env();m=g.model
    assert m.body('pelvis').id==1
    soles=np.array(g._feet).reshape(2,2,2)
    assert np.allclose(m.geom_pos[soles,:][:,:,:,0],[[[-.05,-.05],[.12,.12]]])
    return m,g.data,soles

def enrich(t,required=True):
    m,d,soles=verifier()
    n=t['end']+1
    L=np.empty((n,3))
    matrix=np.empty((3,m.nv))
    bodies=m.geom_bodyid[soles]
    sphere=np.empty((n,2,2,2,3))
    # Green trails in the close-up use the recorded geometry, not a pose interpolator.
    wrist_ids=[m.body(side+'_wrist_yaw_link').id for side in ('left','right')]
    hand=np.empty((n,2,3))
    for j,(q,u) in enumerate(zip(t['qpos'],t['qvel'])):
        d.qpos[:]=q;d.qvel[:]=u
        mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
        # A(q) qdot is independent of the saved subtree velocity calculation.
        mj.mj_angmomMat(m,d,matrix,1)
        L[j]=matrix@u
        hand[j]=d.xpos[wrist_ids]
        sphere[j]=d.xpos[bodies]+np.einsum('abcij,abcj->abci',d.xmat[bodies].reshape(2,2,2,3,3),m.geom_pos[soles])
    if t['angmom'] is None:
        if required:raise ValueError('Recorded angular momentum is missing')
        t['angmom']=L
    if t['angmom'].shape!=(n,3) or not np.isfinite(t['angmom']).all():
        raise ValueError('Incomplete angular momentum')
    np.testing.assert_allclose(t['angmom'],L,atol=2.e-5,rtol=1.e-6)
    t['magnitude']=np.linalg.norm(t['angmom'],axis=1)
    t['wrists']=hand
    t['sole_xy']=sphere[...,:2].reshape(n,2,4,2)[:,:,[0,1,3,2]]
    np.testing.assert_allclose(t['sole_xy'].mean(axis=2),t['feet'][:,:,:2],atol=1.e-5)
    # Signed lateral motion relative to the midpoint of both soles, along the measured pelvic axis.
    yaw=t['track'][:,3]
    mid=t['feet'][:,:,:2].mean(axis=1)
    left=np.column_stack((-np.sin(yaw),np.cos(yaw)))
    t['lateral']=np.sum((t['com'][:,:2]-mid)*left,axis=1)*100
    x,y,z=sphere.transpose(4,0,1,2,3)
    z=z-m.geom_size[soles,0]
    np.testing.assert_allclose(z.mean(axis=3),t['heeltoe'],atol=2e-6)
    dz=z-x*math.tan(math.radians(t['s'].get('slope',0.)))
    for name,x0,x1,y0,y1,z0,z1 in t['solids']:
        if name.startswith('wall'):continue
        mask=(x0<=x)&(x<=x1)&(y0<=y)&(y<=y1)
        dz[mask]=z[mask]-z1
    t['clearance']=dz.mean(axis=3)

class SurfaceStudio(OldStudio):
    grade=0.
    def add(self,typ,size,xyz,col,R=EYE,emission=0.):
        # Terrain-locked grid, reference path, touchdown markers and goal ring.
        # World XY coordinates are invariant. Robot meshes and arrows remain in world axes.
        if self.grade and (typ==CYLINDER or (typ==BOX and size[2]<.01)):
            x,y,z=xyz
            xyz=(x,y,z+x*self.grade)
            R=np.ascontiguousarray((self.incline@R.reshape(3,3)).ravel())
            if typ==BOX and size[0]>1.:size=(size[0]/self.incline[0,0],*size[1:])
        return super().add(typ,size,xyz,col,R,emission)

    def floor(self,t,c):
        if self.grade:
            for j in range(self.s.ngeom):
                g=self.s.geoms[j]
                if g.type==mj.mjtGeom.mjGEOM_PLANE:
                    g.mat[:]=self.incline.reshape(g.mat.shape)
                    # The renderer may recenter an infinite plane about the camera.
                    g.pos[2]=self.grade*g.pos[0]
        return super().floor(t,c)

    def robot(self,t,i,cam):
        theta=math.radians(t['s'].get('slope',0.))
        self.grade=math.tan(theta)
        co=math.cos(theta);si=math.sin(theta)
        self.incline=np.array([[co,0.,-si],[0.,1.,0.],[si,0.,co]])
        settings=dict(cam,z=cam['z']+self.grade*t['reference'][i,0])
        try:
            photo=Stage.view(self,t,i,settings)
        finally:
            self.grade=0.
        if cam['upper']:
            # Follow each measured wrist for 0.36 s in world coordinates, seen by the current lens.
            # History ends at the current sample. No pose fitting or time warping.
            d=ImageDraw.Draw(photo)
            for side,ink in enumerate(('#6ed3ff','#ffc589')):
                pts=[tuple(self.project(p)) for p in t['wrists'][max(0,i-18):i+1,side]]
                if len(pts)>1:
                    d.line(pts,'#122340',width=4);d.line(pts,ink,width=2)
                x,y=pts[-1]
                d.ellipse((x-5,y-5,x+5,y+5),fill=ink,outline='#102238',width=2)
            return photo
        xyz=t['com'][i]
        foot=np.array([xyz[0],xyz[1],ground(t,*xyz[:2])+.005])
        p,q=self.project(xyz),self.project(foot)
        d=ImageDraw.Draw(photo)
        v=q-p
        norm=float(np.linalg.norm(v))
        v/=max(1.e-6,norm)
        for u in np.arange(5,norm-6,8.):
            d.line((tuple(p+v*u),tuple(p+v*(u+4.))),fill=DOT,width=2)
        x,y=p
        d.ellipse((x-6,y-6,x+6,y+6),fill=DOT,outline='#072a32',width=2)
        x,y=q
        d.ellipse((x-9,y-3,x+9,y+3),outline=DOT,width=2)
        if cam['close']:
            sole=self.d.geom_xpos[self.soles].mean(axis=2)
            sole[:,:,2]-=self.model.geom_size[self.soles,0].mean(axis=2)
            if 'heeltoe' in t and not np.allclose(t['heeltoe'][i],sole[:,:,2],atol=1.e-5):
                raise ValueError('Recorded foot heights and current G1 geometry differ')
            for foot,clr in zip(sole,('#6ed3ff','#ffc589')):
                back,front=map(self.project,foot)
                d.line((tuple(back),tuple(front)),fill=clr,width=2)
                for x,y in (back,front):
                    d.ellipse((x-4,y-4,x+4,y+4),fill=clr,outline='#0a172e',width=1)
        return photo
