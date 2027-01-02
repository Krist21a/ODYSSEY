"""A shared, calibrated lens for each replay pair. All 3-D poses are recorded qpos."""
from functools import lru_cache
from pathlib import Path
import math
import sys

import mujoco as mj
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'p17'),str(HERE.parent/'p16'),str(HERE.parent)]
from g1_env import G1Env
from field import layout

W,H=750,520
BOX,CYLINDER,ARROW=mj.mjtGeom.mjGEOM_BOX,mj.mjtGeom.mjGEOM_CYLINDER,mj.mjtGeom.mjGEOM_ARROW
EYE=np.eye(3).ravel()
DOT=[(.23,.78,.98,1.),(1.,.65,.35,1.)]
GOAL=(.96,.66,.27,1.)
FLOOR=(.088,.123,.169,1.)

@lru_cache(maxsize=64)
def vec(x):
    return np.array(x,dtype=np.float64)

@lru_cache(maxsize=128)
def rot(theta):
    c,s=math.cos(theta),math.sin(theta)
    return np.array((c,-s,0,s,c,0,0,0,1.))

@lru_cache(maxsize=64)
def color(rgb):
    return np.array(rgb,dtype=np.float32)

def height(solids,x,y):
    return max((z1 for name,a,b,c,d,_,z1 in solids if a<=x<=b and c<=y<=d and not name.startswith('wall')),default=0.)

def footfalls(contact,feet):
    """Leave a dot at each new support, at the recorded centroid, without inferring steps."""
    return [(i,j,feet[i,j,0],feet[i,j,1]) for i,j in np.argwhere(contact[1:]&~contact[:-1])+[1,0]]

def prepare(data):
    ref=data['reference']
    kind=data['s']['terrain']
    solids=layout(kind)
    data['solids']=solids
    data['feet_marks']=footfalls(data['contact'],data['feet'])
    data['goals']=[]
    for _,b,v,w in data['s'].get('segments',[]):
        if b<len(ref)-1 and abs(v)+abs(w)>.0001 and np.allclose(ref[b],ref[b+1]) and b<data['s']['b']:
            data['goals'].append(ref[b])
    data['goals'].append(ref[-1])
    dist=np.linalg.norm(np.diff(ref[:,:2],axis=0),axis=1).cumsum()
    # Even spatial spacing in both constant-speed and variable-speed commands.
    ix=np.searchsorted(dist,np.arange(.012,dist[-1],.042))+1
    data['course']=[(x,y,height(solids,x,y)+.002) for x,y in ref[ix,:2]]

def lens(case,tracks):
    """Determine a common composition once, driven by the planned route, never by body oscillations."""
    ref=tracks[0]['reference']
    close=case.get('close',bool(case.get('slow'))) or case.get('view')=='feet'
    view=case.get('view','side')
    a={'side':100.,'oblique':122.,'front':175.,'feet':103.}[view]
    elev={'side':-9.,'oblique':-18.,'front':-11.,'feet':-10.}[view]
    if close:elev=-11.
    # Put the mid-route heading in the selected view, including bends and turns.
    a+=math.degrees(ref[len(ref)//2,2])
    distance,z=(1.51,.287) if close else (3.19,.662)
    if view=='oblique' and not close:distance=3.34
    if view=='front' and not close:distance=3.18
    if tracks[0]['s']['terrain']!='flat':z+=.014
    data=dict(view=view,azimuth=a,elevation=elev,distance=distance,close=close,z=z)
    # A camera with a fixed offset for every pair. No translation of individual trajectories.
    indices=np.arange(len(ref))
    xys=np.stack([t['qpos'][np.minimum(indices,len(t['qpos'])-1),:2] for t in tracks])
    depart=xys-ref[None,:,:2]
    finite=np.isfinite(depart).all()
    if not finite:raise ValueError('nonfinite camera coordinates')
    axis=np.array([math.sin(math.radians(a)),-math.cos(math.radians(a))])
    sideways=depart@axis
    left=min(0.,float(sideways.min()))
    right=max(0.,float(sideways.max()))
    bias=.46*(left+right)
    data['shift']=bias*axis
    if right-left>1.38 and not close:
        data['distance']=max(distance,(right-left+.83)/.737)
    return data

class Stage:
    """Use the unmodified local G1 mesh assets. Only rendering properties are changed."""
    def __init__(self):
        env=G1Env()
        m=self.model=env.model
        self.d=env.data
        m.vis.global_.offheight=H
        m.vis.global_.offwidth=W
        m.vis.global_.fovy=29.5
        m.vis.quality.shadowsize=1536
        m.vis.quality.offsamples=4
        m.vis.headlight.ambient[:]=(.30,.30,.355)
        m.vis.headlight.diffuse[:]=(.205,.21,.22)
        m.vis.headlight.specular[:]=(.12,.12,.14)
        m.geom_rgba[0]=FLOOR
        m.mat_rgba[0]=(.13,.147,.185,1.)
        m.mat_rgba[1]=(.77,.794,.833,1.)
        m.mat_shininess[:]=.29
        m.mat_specular[:]=(.52,.37)
        m.vis.map.fogstart=1.62
        m.vis.map.fogend=3.5
        m.vis.rgba.fog[:]=(.073,.097,.17,1.)
        self.cam=mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.opt=mj.MjvOption()
        self.opt.geomgroup[3:]=0
        self.r=mj.Renderer(m,H,W)
        self.s=self.r.scene

    def add(self,typ,size,xyz,col,R=EYE,emission=0.):
        s=self.s
        g=s.geoms[s.ngeom]
        mj.mjv_initGeom(g,typ,vec(size),np.asarray(xyz,dtype=float),R,color(col))
        g.emission=emission
        s.ngeom+=1
        return g

    def light(self,xyz,col,shadow=False):
        L=self.s.lights[self.s.nlight]
        self.s.nlight+=1
        L.type=mj.mjtLightType.mjLIGHT_DIRECTIONAL
        L.pos[:]=xyz
        L.dir[:]=-xyz/np.linalg.norm(xyz)
        L.diffuse[:]=col
        L.specular[:]=np.asarray(col)*.68
        L.attenuation[:]=[1,0,0]
        L.headlight=False
        L.castshadow=shadow
        L.cutoff=180
        L.texid=-1

    def floor(self,t,c):
        solids=t['solids']
        if solids:
            for j in range(self.s.ngeom):
                g=self.s.geoms[j]
                if g.type==mj.mjtGeom.mjGEOM_PLANE:g.pos[2]=-.23
        # Large distant backdrop covers rays looking above the ground plane.
        p=math.radians(c.azimuth)
        back=np.array((math.cos(p),math.sin(p),0.))
        right=np.array((math.sin(p),-math.cos(p),0.))
        up=np.array((0.,0.,1.))
        self.add(BOX,(.075,20.,10.),c.lookat+back*7.,(.12,.15,.248,1.),rot(p),.28)
        self.light(2.8*right-2.95*back+5.4*up,(.79,.78,.76),True)
        self.light(-1.9*right+2.45*back+1.68*up,(.55,.38,.85))
        self.light(2.2*right+2.15*back+.98*up,(.13,.42,.53))
        for name,x0,x1,y0,y1,z0,z1 in solids:
            rgba=FLOOR
            if name.startswith('wall'):rgba=(.23,.42,.48,.13 if name=='wallR' else .33)
            elif name=='step':rgba=(.135,.168,.226,1.)
            elif name=='bottom':rgba=(.02,.024,.04,1.)
            elif z1>0.:rgba=(.54,.30,.155,1.)
            self.add(BOX,((x1-x0)/2,(y1-y0)/2,(z1-z0)/2),((x0+x1)/2,(y0+y1)/2,(z0+z1)/2),rgba)
            if name.startswith('wall'):
                for z in (.008,z1):
                    self.add(BOX,((x1-x0)/2,.008,.004),((x0+x1)/2,(y0+y1)/2,z),(.38,.76,.91,.92))
            elif name in ('step','after_gap'):
                self.add(BOX,(.006,.93,.0005),(x0+.003,0.,z1+.0008),(.96,.65,.28,1.),emission=.12)
        zones=[(x0,x1,y0,y1,z1) for name,x0,x1,y0,y1,z0,z1 in solids if name in ('floor','after_gap','step')]
        if not zones:zones=[(-6.,6.,-5.,5.,0.)]
        for x0,x1,y0,y1,z in zones:
            for n in range(-10,13):
                v=n*.5
                thick=.0015 if n%2 else .002
                col=(.117,.154,.209,1.) if n%2 else (.145,.178,.238,1.)
                if z>0:col=(.17,.20,.257,1.)
                if x0<v<x1:self.add(BOX,(thick,(y1-y0)/2,.00025),(v,(y0+y1)/2,z+.00055),col)
                if y0<v<y1:self.add(BOX,((x1-x0)/2,thick,.00025),((x0+x1)/2,v,z+.00055),col)
        # Reference dots and a 5 cm target ring are visual markers, never collision objects.
        for pos in t['course']:
            self.add(CYLINDER,(.0065,.0006,0.),pos,(.77,.78,.90,1.),emission=.22)
        for gx,gy,theta in t['goals']:
            self.goal(gx,gy,theta,solids)

    def goal(self,gx,gy,theta,solids):
        gz=height(solids,gx,gy)+.00265
        for j in range(20):
            a=j*math.pi*.1
            self.add(BOX,(.0025,.0082,.0007),(gx+.05*math.cos(a),gy+.05*math.sin(a),gz),GOAL,rot(a),.30)
        for sign in (-1,1):
            x=gx-.242*sign*math.sin(theta)
            y=gy+.242*sign*math.cos(theta)
            self.add(BOX,(.0035,.165,.0007),(x,y,gz),GOAL,rot(theta),.27)
        self.add(CYLINDER,(.009,.0008,0.),(gx,gy,gz),GOAL,emission=.4)

    def view(self,t,i,settings):
        q=t['qpos'][i]
        d=self.d
        d.qpos[:]=q
        mj.mj_fwdPosition(self.model,d)
        c=self.cam
        c.lookat[:2]=t['reference'][i,:2]+settings['shift']
        c.lookat[2]=settings['z']
        c.distance=settings['distance']
        c.azimuth=settings['azimuth']
        c.elevation=settings['elevation']
        self.r.update_scene(d,c,scene_option=self.opt)
        self.floor(t,c)
        for k,j,x,y in t['feet_marks']:
            if k>i:break
            if k==1:continue
            self.add(CYLINDER,(.013,.0008,0.),(x,y,height(t['solids'],x,y)+.0036),DOT[j],emission=.22)
        force=t['push'][i]
        mag=math.hypot(*force)
        if mag>.01:
            arrow=self.add(ARROW,(0.,0.,0.),(0.,0.,0.),(1.,.23,.075,1.),emission=.37)
            tip=np.r_[q[:2],q[2]+.14]
            tail=tip-np.r_[force,0.]*.49/mag
            mj.mjv_connector(arrow,ARROW,.024,tail,tip)
        return Image.fromarray(self.r.render())

    def close(self):
        self.r.close()
