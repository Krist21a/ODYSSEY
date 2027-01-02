"""P2.1.5. Official Unitree G1 Inspire DFQ (unitree_ros 247d4bb35c692b82bd83e39a9ef710d6747c9c53) right end effector on G1. Fixture and interlock adapted from p116/cabinet.py."""
import sys,json
import copy
import math
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np

ASSET=Path(__file__).resolve().parents[2]/'ASTERIA/assets/unitree_g1'
STEP=.002
DOOR_OPEN=.55
LEVER_ON=.414
HOLD=70
MIN_FORCE=.065
MIN_IMPULSE=.001
def _vec(x):
    return ' '.join(str(float(v)) for v in x)

@lru_cache(maxsize=1)
def _template():
    root=ET.parse(ASSET/'g1.xml').getroot()
    meshdir=ASSET/root.find('compiler').get('meshdir')
    files={m.get('file'):(meshdir/m.get('file')).read_bytes() for m in root.findall('asset/mesh')}
    root.find('compiler').set('meshdir','')
    w=root.find('worldbody')
    ET.SubElement(w,'geom',name='floor',type='plane',size='0 0 .1',rgba='.22 .26 .31 1')
    for key in root.findall('.//key'):
        key.set('qpos',key.get('qpos')+' 0 0')
    for side in ('right','left'):
        # The rubber hand was visual only. MuJoCo uses its convex hull for contact.
        wrist=w.find(f".//body[@name='{side}_wrist_yaw_link']")
        rubber=wrist.find(f"geom[@mesh='{side}_rubber_hand']")
        assert rubber.get('class')=='visual'
        ET.SubElement(wrist,'geom',name=side+'_palm',type='mesh',mesh=rubber.get('mesh'),
                      pos=rubber.get('pos'),contype='4',conaffinity='2',density='0',group='3',rgba='0 0 0 0')
    cabinet=ET.SubElement(w,'body',name='cabinet',pos='.285 -.12 0')
    dark='.092 .135 .16 1'
    shell='.327 .403 .405 1'
    edge='.46 .56 .58 1'
    orange='.91 .38 .08 1'
    def geom(parent,name,pos,size,color=shell,kind='box',physical=True):
        return ET.SubElement(parent,'geom',name='cab_'+name,type=kind,size=_vec(size),pos=_vec(pos),
             rgba=color,contype='2' if physical else '0',conaffinity='1' if physical else '0',
             priority='2',solref='.008 1',solimp='.94 .995 .001',friction='.42 .004 .001')
    # Unitary closed plinth and broad, recessed working bay. Hinge slots remain clear.
    geom(cabinet,'back',(.242,0,.795),(.027,.375,.795),dark)
    for sign,side in ((-1,'r'),(1,'l')):
        geom(cabinet,'side_'+side,(.118,sign*.358,.795),(.103,.017,.795))
        geom(cabinet,'rail_'+side,(.014,sign*.357,.795),(.006,.014,.755),edge)
    geom(cabinet,'base',(.126,0,.382),(.092,.341,.382))
    geom(cabinet,'sill',(.119,0,.785),(.096,.341,.021),dark)
    geom(cabinet,'head',(.126,0,1.412),(.092,.341,.178))
    geom(cabinet,'top',(.119,0,1.212),(.096,.341,.022),dark)
    geom(cabinet,'label',(.029,0,1.383),(.005,.241,.065),dark)
    for n in range(6):
        geom(cabinet,'vent_'+str(n),(.031,0,.177+.049*n),(.004,.252,.009),dark)
    for n in range(4):
        geom(cabinet,'lamp_'+str(n),(.021,-.18+.12*n,1.383),(.004,.038,.019),'.14 .21 .23 1')
    # Horizontal -Y hinge. Light counterbalanced door with dry bearing friction.
    door=ET.SubElement(cabinet,'body',name='door',pos='.012 -.03 1.17')
    ET.SubElement(door,'inertial',mass='.105',pos='0 0 -.004',diaginertia='.00165 .0009 .0013')
    ET.SubElement(door,'joint',name='door',type='hinge',axis='0 -1 0',limited='true',range='0 1.38',
                  damping='.025',armature='.00035',frictionloss='.016',solreffriction='.004 1',
                  solreflimit='.006 1')
    geom(door,'door',(.003,0,-.075),(.008,.155,.075),shell)
    geom(door,'door_pad',(-.008,0,-.098),(.004,.140,.047),orange)
    # Partial mechanical cover. At rest it overlaps the upper 12 mm of the
    # lower rocker. Its sweep radius leaves clearance above the retracted pad.
    geom(door,'lip',(.003,0,-.1695),(.008,.155,.0195),edge)
    geom(door,'hinge',(0,0,0),(.011,.174),edge,'cylinder').set('euler','1.570796326795 0 0')
    # Positive +Y rotation takes lever tip along +X. Above-pivot mass crosses its
    # gravitational potential maximum at atan(.015/.056) rad. Two stable end stops.
    lever=ET.SubElement(cabinet,'body',name='lever',pos='.103 0 .851')
    ET.SubElement(lever,'inertial',mass='.175',pos='-.015 0 .056',diaginertia='.00085 .00065 .00062')
    ET.SubElement(lever,'joint',name='lever',type='hinge',axis='0 1 0',limited='true',range='0 .545',
                  damping='.020',frictionloss='.006',armature='.00045',solreffriction='.004 1',
                  solreflimit='.006 1')
    geom(lever,'stem',(.005,0,.051),(.010,.023,.049),edge)
    geom(lever,'lever_pad',(-.004,0,.104),(.009,.104,.038),'.78 .22 .045 1')
    geom(lever,'axle',(0,0,0),(.015,.119),dark,'cylinder').set('euler','1.570796326795 0 0')
    add_digits(root,w)
    files.update({p.name:p.read_bytes() for p in (DFQ/'meshes').glob('*.STL')})
    return root,files

@lru_cache(maxsize=1)
def compiled():
    root,files=_template()
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'),assets=files)
    assert (m.nu,m.nq)==(35,50) and m.jnt_qposadr[-1]==49
    return m
def build(x=.285,y=-.12,resistance=1.,locked=False,gravity=9.81):
    values=np.asarray([x,y,resistance,gravity],float)
    if not np.all(np.isfinite(values)) or gravity<=0 or resistance<=0:raise ValueError(values)
    m=copy.copy(compiled())
    m.body('cabinet').pos[:2]=x,y
    m.opt.gravity[:]=[0,0,-gravity]
    m.dof_frictionloss[-1]*=resistance
    m.dof_damping[-1]*=resistance
    if locked:
        m.jnt_range[-1]=[0,.002]
        m.dof_frictionloss[-1]=5.
        m.dof_damping[-1]=2.
    return m

class Monitor:
    """Observe after every physics step, before any call to mj_forward.
    Forces are summed positive normal forces at actual palm/door and palm/lever contacts.
    Read events as list of {kind, t, door, lever, fd, fl}. Power latches on once.
    """
    def __init__(self,m):
        self.m=m
        self.hands=set(int(m.geom(s+'_palm').id) for s in ('right','left'))
        self.hands.update(i for i in range(m.ngeom) if m.geom(i).name.startswith('dex_'))
        self.doors={m.geom(k).id for k in ('cab_door','cab_door_pad','cab_lip')}
        self.levers={m.geom('cab_lever_pad').id}
        self.wrench=np.zeros(6)
        self.door=self.lever=self.fd=self.fl=self.peak=self.peak_d=self.peak_l=0.
        self.imp_d=self.imp_l=0.
        self.opened=self.power=self.touched_d=self.touched_l=False
        self.events=[];self.hold=0;self.t_on=None;self.last=None
        self.contact_time_d=self.contact_time_l=0.
    def _event(self,kind,t):
        self.events.append(dict(kind=kind,t=float(t),door=self.door,lever=self.lever,fd=self.fd,fl=self.fl))
    def step(self,d):
        if self.last is not None and abs((d.time-self.last)-STEP)>1.e-8:raise ValueError('Monitor requires consecutive 2 ms integration steps')
        self.last=d.time
        self.door=float(d.qpos[-2]);self.lever=float(d.qpos[-1])
        fd=fl=0.
        pairs=d.contact.geom
        for i in range(d.ncon):
            a=int(pairs[i,0]);b=int(pairs[i,1])
            if a in self.hands:k=b
            elif b in self.hands:k=a
            else:continue
            if k not in self.doors and k not in self.levers:continue
            mj.mj_contactForce(self.m,d,i,self.wrench)
            fn=max(0.,float(self.wrench[0]))
            if k in self.doors:fd+=fn
            else:fl+=fn
        self.fd=fd;self.fl=fl
        self.peak_d=max(self.peak_d,fd);self.peak_l=max(self.peak_l,fl)
        self.peak=max(self.peak,fd+fl)
        if fd>=MIN_FORCE:
            self.imp_d+=fd*STEP;self.contact_time_d+=STEP
            if not self.touched_d and self.imp_d>=MIN_IMPULSE and self.contact_time_d>=.004:
                self.touched_d=True;self._event('door_contact',d.time)
        if not self.opened and self.touched_d and self.door>=DOOR_OPEN:
            self.opened=True;self._event('door_open',d.time)
        if fl>=MIN_FORCE and self.opened and self.door>=DOOR_OPEN:
            self.imp_l+=fl*STEP;self.contact_time_l+=STEP
            if not self.touched_l and self.imp_l>=MIN_IMPULSE and self.contact_time_l>=.004:
                self.touched_l=True;self._event('lever_contact',d.time)
        if not self.power:
            ok=self.touched_l and self.door>=DOOR_OPEN and self.lever>=LEVER_ON and abs(d.qvel[-1])<.45
            self.hold=self.hold+1 if ok else 0
            if self.hold>=HOLD:
                self.power=True;self.t_on=float(d.time);self._event('power_on',d.time)
        return self.power
HERE=Path(__file__).resolve().parent
T=HERE.parent;BASE=T.parent/'films/AfterTwelveYears_II'
sys.path.insert(0,str(T))
from p116 import cabinet as oldcab
SCENE=json.loads(str(np.load(BASE/'take.npz')['scenario']))
DIGITS=('thumb','index','middle','ring','little')
DFQ=HERE/'DFQ'
def add_digits(root,w):
    u=ET.parse(DFQ/'g1.urdf').getroot()
    parent=w.find(".//body[@name='right_wrist_yaw_link']")
    parent.remove(parent.find("geom[@mesh='right_rubber_hand']"))
    parent.remove(parent.find("geom[@name='right_palm']"))
    def inertia(l):
        a=l.find('inertial');v=a.find('inertia')
        assert a.find('origin').get('rpy')=='0 0 0'
        return dict(pos=a.find('origin').get('xyz'),mass=a.find('mass').get('value'),fullinertia=' '.join(v.get(k) for k in ('ixx','iyy','izz','ixy','ixz','iyz')))
    I=parent.find('inertial');I.attrib.clear();I.attrib.update(inertia(u.find("link[@name='right_wrist_yaw_link']")))
    bodies={'right_wrist_yaw_link':parent}
    eq=root.find('equality')
    if eq is None:eq=ET.SubElement(root,'equality')
    # Consecutive parts of the thumb saddle overlap at rest under convexification.
    contact=root.find('contact')
    if contact is None:contact=ET.SubElement(root,'contact')
    ET.SubElement(contact,'exclude',body1='R_hand_base_link',body2='R_thumb_proximal')
    counts=dict.fromkeys(DIGITS,0)
    for j in u.findall('joint'):
        if not j.get('name').startswith('R_'):continue
        n=j.find('child').get('link');link=u.find("link[@name='%s']"%n)
        o=j.find('origin');q=np.empty(4);mj.mju_euler2Quat(q,np.fromstring(o.get('rpy'),sep=' '),'XYZ')
        b=bodies[n]=ET.SubElement(bodies[j.find('parent').get('link')],'body',name=n,pos=o.get('xyz'),quat=_vec(q))
        ET.SubElement(b,'inertial',**inertia(link))
        vis=link.find('visual');mesh=vis.find('geometry/mesh').get('filename')
        assert link.find('collision/geometry/mesh').get('filename')==mesh
        ET.SubElement(root.find('asset'),'mesh',name=n,file=Path(mesh).name)
        gn='right_palm'
        if j.get('type')!='fixed':
            finger=n.split('_')[1].replace('pinky','little')
            gn='dex_'+finger+'_'+str(counts[finger]);counts[finger]+=1
            lim=j.find('limit');rng=lim.get('lower')+' '+lim.get('upper')
            ET.SubElement(b,'joint',name=j.get('name'),type='hinge',axis=j.find('axis').get('xyz'),range=rng,limited='true',damping='.012',armature='.00011')
            mimic=j.find('mimic')
            if mimic is not None:
                ET.SubElement(eq,'joint',joint1=j.get('name'),joint2=mimic.get('joint'),polycoef='0 '+mimic.get('multiplier')+' 0 0 0',solref='.004 1',solimp='.99 .999 .001')
            else:
                ET.SubElement(root.find('actuator'),'position',name=j.get('name'),joint=j.get('name'),kp='4.5',kv='.060',ctrlrange=rng,inheritrange='0',forcerange='-1 1')
        ET.SubElement(b,'geom',type='mesh',name=gn,mesh=n,rgba=vis.find('material/color').get('rgba'),contype='4',conaffinity='7',density='0',priority='3',friction='1.18 .003 .001',solref='.007 1',solimp='.91 .995 .001',condim='4')
    for key in root.findall('.//key'):
        key.set('qpos',key.get('qpos')+' 0'*12);key.set('ctrl',key.get('ctrl')+' 0'*6)
def world(old=False,case=None):
    c=SCENE if case is None else case
    x,y=c['dist']+.285,c['side']-.120
    mod=oldcab if old else sys.modules[__name__]
    m=mod.build(x=x,y=y,resistance=c['resistance'],locked=c['locked'],gravity=c['g'])
    d=mj.MjData(m)
    feet=np.array([np.flatnonzero((m.geom_bodyid==m.body(n+'_ankle_roll_link').id)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE)) for n in ('left','right')])
    m.geom_friction[feet,0]=c['mu']
    mj.mj_resetDataKeyframe(m,d,m.key('stand').id)
    rng=np.random.default_rng(int(c['seed']))
    mj.mju_quatIntegrate(d.qpos[3:7],rng.uniform(-.008,.008,3),1.)
    d.qpos[7:36]+=rng.uniform(-.004,.004,29)
    d.qvel[3:6]=rng.uniform(-.018,.018,3)
    mj.mj_fwdPosition(m,d)
    d.qpos[2]+=.00004-np.min(d.geom_xpos[feet,2]-m.geom_size[feet,0])
    if not c['locked']:
        m.dof_damping[-1]=c['damping']*.020
        m.dof_frictionloss[-1]=c['friction']*.006
    mj.mj_forward(m,d)
    return m,d,mod.Monitor(m),feet,x,y
if __name__=='__main__':
    for o in [False,True]:
        m,d,mon,feet,x,y=world(o);print(m.nu,m.nq,m.body_mass.sum(),d.ncon,x,y)
