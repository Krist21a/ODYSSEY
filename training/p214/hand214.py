"""P2.1.4. Custom five-digit right end effector on G1. Fixture and interlock adapted from p116/cabinet.py."""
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
    return root,files

@lru_cache(maxsize=1)
def compiled():
    root,files=_template()
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'),assets=files)
    assert (m.nu,m.nq)==(39,48) and m.jnt_qposadr[-1]==47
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
# Proximal pivot xyz, first and second phalange lengths in metres.
SPECS=[(.079,-.009,-.024,.061,.060),(.098,.030,.015,.046,.043),(.100,.010,.016,.048,.045),(.097,-.010,.015,.045,.042),(.092,-.030,.013,.041,.038)]
def add_digits(root,w):
    parent=w.find(".//body[@name='right_wrist_yaw_link']")
    parent.remove(parent.find("geom[@mesh='right_rubber_hand']"))
    parent.remove(parent.find("geom[@name='right_palm']"))
    white='.79 .835 .88 1';black='.051 .077 .108 1';trim='.39 .52 .65 1';soft='.10 .135 .16 1';gold='.96 .49 .13 1'
    def solid(b,kind,name,size,col,physical=False,**attrs):
        kw=dict(type=kind,name=name,size=_vec(size),rgba=col,density='0',contype='4' if physical else '0',conaffinity='7' if physical else '0',group='0' if physical else '2')
        if physical:kw.update(friction='1.18 .003 .001',priority='3',solref='.007 1',solimp='.91 .995 .001',condim='4')
        return ET.SubElement(b,'geom',**kw,**attrs)
    solid(parent,'box','right_palm',(.027,.039,.020),black,True,pos='.068 0 0')
    solid(parent,'box','clamshell',(.023,.036,.004),white,pos='.068 0 .021')
    solid(parent,'box','panel',(.014,.023,.001),trim,pos='.068 0 .025')
    for side in (-1,1):
        solid(parent,'box','cap_'+str(side),(.022,.002,.015),white,pos=_vec([.069,.039*side,0]))
    # Repartition the original terminal mass; match composite inertia with fingers extended.
    I=parent.find('inertial');mass=float(I.get('mass'));cm=np.fromstring(I.get('pos'),sep=' ')
    R=np.zeros(9);mj.mju_quat2Mat(R,np.fromstring(I.get('quat'),sep=' '));R=R.reshape(3,3)
    par=lambda x:np.eye(3)*(x@x)-np.outer(x,x)
    It=R@np.diag(np.fromstring(I.get('diaginertia'),sep=' '))@R.T+mass*par(cm)
    moment=mass*cm
    for di,(finger,(x,y,z,l1,l2)) in enumerate(zip(DIGITS,SPECS)):
        b=parent;sgn=-1 if di==0 else 1
        for j,L in enumerate((l1,l2)):
            name='dex_'+finger+'_'+str(j)
            b=ET.SubElement(b,'body',name=name,pos=_vec([x,y,z] if j==0 else [l1,0,0]))
            rng='-.65 1.15' if j==0 else '-.5 1.4'
            ET.SubElement(b,'joint',name=name,axis=_vec([0,sgn,0]),range=rng,limited='true',armature='.00014',damping='.008',frictionloss='.0007')
            ET.SubElement(root.find('actuator'),'position',name=name,joint=name,kp='2.9' if j==0 else '2.1',kv='.041' if j==0 else '.032',ctrlrange=rng,inheritrange='0',forcerange='-.43 .43')
            dm=.0047 if j==0 else .0039
            p=np.array([x+(l1 if j else 0)+L/2,y,z])
            diag=np.array([dm*.008**2/2,dm*(L**2/12+.008**2/4),dm*(L**2/12+.008**2/4)])
            ET.SubElement(b,'inertial',mass=str(dm),pos=_vec([L/2,0,0]),diaginertia=_vec(diag))
            It-=np.diag(diag)+dm*par(p);moment-=p*dm;mass-=dm
            rad=.010 if di==0 else .0084
            solid(b,'capsule',name,[rad],soft,True,fromto=_vec([.002,0,0,L-(.006 if j else .003),0,0]))
            solid(b,'cylinder',name+'_hub',[rad*1.08,.009],black,euler='1.5707963268 0 0')
            solid(b,'cylinder',name+'_axle',[rad*.60,.0093],trim,euler='1.5707963268 0 0')
            solid(b,'cylinder',name+'_pin',[rad*.32,.0094],gold,euler='1.5707963268 0 0')
            solid(b,'capsule',name+'_shell',[rad*.81],white,fromto=_vec([.012,0,sgn*.003,L-.012,0,sgn*.003]))
            if j:solid(b,'sphere','dex_'+finger+'_tip',[rad+.0006],soft,True,pos=_vec([L,0,0]))
    cm=moment/mass;It-=mass*par(cm);I.attrib.clear()
    I.attrib.update(pos=_vec(cm),mass=str(mass),fullinertia=_vec([*It.diagonal(),It[0,1],It[0,2],It[1,2]]))
    for key in root.findall('.//key'):
        key.set('qpos',key.get('qpos')+' 0'*10);key.set('ctrl',key.get('ctrl')+' 0'*10)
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
