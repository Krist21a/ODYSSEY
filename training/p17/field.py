"""Deterministic, collision-enabled test tracks. All coordinates in metres."""
from lab import *
import xml.etree.ElementTree as ET
# Each solid is (name, xmin, xmax, ymin, ymax, zmin, zmax).
def layout(kind):
    solids=[]
    if kind=='flat':return []
    def rect(name,x,y,x1,y1,z,zmin=0.):solids.append((name,x,x1,y,y1,zmin,z))
    if kind in ['gap','route']:
        x=.44 if kind=='gap' else .79
        rect('floor',-6,-3,x,3,0.,-.18)
        rect('after_gap',x+.065,-3,6,3,0.,-.18)
        rect('bottom',x,-3,x+.065,3,-.14,-.18)
    else:rect('floor',-6,-3,6,3,0.,-.18)
    if kind in ('sill','route'):
        rect('sill',.348,-.62,.385,.62,.016)
    if kind in ('shards','lane'):
        rect('shardL',.31,.039,.374,.24,.013)
        rect('shardR',.486,-.24,.56,-.042,.021)
        rect('shardC',.63,-.10,.703,.13,.011)
    if kind in ('riser','route','high'):
        x=.45 if kind!='route' else 1.097
        rect('step',x,-1.,4.,1.,.032 if kind=='riser' else .050 if kind=='high' else .024)
    if kind in ('lane','route'):
        end=1.03 if kind=='lane' else 1.61
        rect('wallL',.205,.323,end,.373,1.1)
        rect('wallR',.205,-.373,end,-.323,1.1)
    assert len(solids)>1,kind
    return solids

class Ground(G1Env):
    def __init__(self,kind):
        root=ET.parse(ASSET/'g1.xml').getroot()
        compiler=root.find('compiler')
        directory=ASSET/compiler.get('meshdir')
        files={g.get('file'):(directory/g.get('file')).read_bytes() for g in root.findall('asset/mesh')}
        compiler.set('meshdir','')
        body=root.find('worldbody')
        self.wall_ids=[]
        for idx,(name,x0,x1,y0,y1,z0,z1) in enumerate(layout(kind)):
            size=[(x1-x0)/2,(y1-y0)/2,(z1-z0)/2]
            pos=[(x1+x0)/2,(y1+y0)/2,(z1+z0)/2]
            body.insert(idx,ET.Element('geom',name=name,type='box',size=' '.join(map(str,size)),pos=' '.join(map(str,pos))))
            if name.startswith('wall'):self.wall_ids.append(idx)
        self.floor_count=len(layout(kind))
        m=self.model=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'),assets=files)
        assert (m.nq,m.nv,m.nu,m.opt.timestep)==(36,35,29,.002)
        assert np.all(m.geom_bodyid[:self.floor_count]==0) and m.geom('floor').id==0
        self.horizon=600;self.data=mj.MjData(m);self.key=m.key('stand').id
        self.stand=m.key_ctrl[self.key].copy()
        self._lo,self._hi=m.actuator_ctrlrange.T
        self._torso=m.body('torso_link').id;self._floor=0
        self._feet=np.array([np.flatnonzero((m.geom_bodyid==m.body(side+'_ankle_roll_link').id)&
             (m.geom_type==mj.mjtGeom.mjGEOM_SPHERE)) for side in ('left','right')])
        self._last=np.zeros(29);self._schedule=np.zeros((600,2))
        assert self._feet.shape==(2,4)
    def reset(self,seed,push=False):
        super().reset(seed,False)
        rng=np.random.default_rng(seed+41741)
        self.data.qpos[:2]+=rng.uniform([-.022,-.011],[.022,.011])
        mj.mj_forward(self.model,self.data)
        self._xy,self._touch=self._feet_state()
        return self._obs()

def course(seed,kind,mu=.6,v=.194):
    return case(seed,v,0.,(),512 if kind=='route' else 354,25,65,9.81,mu,kind)
