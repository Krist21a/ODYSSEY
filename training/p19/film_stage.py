"""Render original G1 meshes, actual COM markers and 17-point CMU skeletons in 3-D."""
import math
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw
from film_data import HUMAN_BONES
from cinema_stage import Stage,W,H,height

SPHERE=mj.mjtGeom.mjGEOM_SPHERE
CAPSULE=mj.mjtGeom.mjGEOM_CAPSULE
WHITE=(.79,.84,.94,1.)
GRAPHITE=(.15,.22,.32,1.)
CYAN=(.22,.68,.9,1.)
GOLD=(1.,.51,.19,1.)
DOT='#7ff6ce'
GROUND=dict(solids=[],goals=[],course=[])

class Studio(Stage):
    def __init__(self):
        super().__init__()
        self.model.vis.headlight.ambient[:]=(.325,.328,.38)
        self.model.vis.headlight.specular[:]=(.18,.19,.21)
        # Four sole spheres per foot, ordered rear-left/right then front-left/right.
        self.soles=[]
        for side in ('left','right'):
            body=self.model.body(side+'_ankle_roll_link').id
            geom=np.flatnonzero((self.model.geom_bodyid==body)&(self.model.geom_type==SPHERE))
            if geom.size!=4 or not np.allclose(self.model.geom_pos[geom,0],[-.05,-.05,.12,.12]):
                raise ValueError('G1 sole contact geometry changed')
            self.soles.append(geom.reshape(2,2))
        self.soles=np.asarray(self.soles)

    def human(self,h,index,cam):
        # This scene contains the measured human skeleton only. The robot is hidden.
        pts=h['points'][index]
        c=self.cam
        near=cam['close']
        c.azimuth={'front':175.,'oblique':122.,'side':100.,'feet':103.}[cam['view']]+.5*h['yaw_change_deg']
        c.elevation=cam['elevation']
        c.distance=2.14 if near else 3.82
        c.lookat[:]=[pts[0,0],pts[0,1],.39 if near else .79]
        self.opt.geomgroup[2]=0
        try:self.r.update_scene(self.d,c,scene_option=self.opt)
        finally:self.opt.geomgroup[2]=1
        self.floor(GROUND,c)
        for a,b in HUMAN_BONES:
            col=WHITE if a==0 or b in (9,10,11,14) else CYAN if b in (2,3,4,12,13) else GOLD
            radius=.043 if (a,b)==(0,9) else .032 if b in (1,2,3,5,6,7) else .021
            rod=self.add(CAPSULE,(0.,0.,0.),(0.,0.,0.),col)
            mj.mjv_connector(rod,CAPSULE,radius,pts[a],pts[b])
        for j,p in enumerate(pts):
            col=WHITE
            if j in (2,3,4,11,12,13):col=CYAN
            if j in (6,7,8,14,15,16):col=GOLD
            r=.098 if j==10 else .057 if j in (0,9) else .044 if j in (2,3,6,7) else .026 if j in (4,8) else .034
            self.add(SPHERE,(r,0.,0.),p,col)
        return Image.fromarray(self.r.render())

    def project(self,p):
        # MuJoCo free camera is a symmetric pinhole when no stereo mode is active.
        c=self.cam
        a,b=math.radians(c.azimuth),math.radians(c.elevation)
        forward=np.array([math.cos(a)*math.cos(b),math.sin(a)*math.cos(b),math.sin(b)])
        right=np.array([math.sin(a),-math.cos(a),0.])
        up=np.cross(right,forward)
        v=p-c.lookat
        depth=c.distance+float(v@forward)
        scale=.5*H/(math.tan(math.radians(self.model.vis.global_.fovy)/2.)*depth)
        return np.array([W*.5+scale*(v@right),H*.5-scale*(v@up)])

    def robot(self,t,i,cam):
        photo=super().view(t,i,cam)
        if cam['upper']:return photo
        xyz=t['com'][i]
        foot=np.array([xyz[0],xyz[1],height(t['solids'],*xyz[:2])+.005])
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
