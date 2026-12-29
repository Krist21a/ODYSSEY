"""Make two small, deterministic MJCF scenes and verify the 2D route graph against their collision boxes.
This performs no learning and sends no commands to hardware.
"""
from layout import ROOT,export
import os,json,math,heapq,hashlib
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
os.chdir(ROOT)
data=export()
pts=data['points']
src='assets/unitree_g1/g1.xml'
sig=json.load(open('assets/sources.json'))['sha256']
for name,sha in sig.items():
    assert hashlib.sha256((ROOT/'assets/unitree_g1'/name).read_bytes()).hexdigest()==sha,name
def fmt(v):return ' '.join(f'{x:.9g}' for x in v)
def create(opened):
    tree=ET.parse(src)
    root=tree.getroot();root.set('model','ASTERIA_G1')
    root.find('compiler').set('meshdir','../assets/unitree_g1/assets')
    root.find('option').set('gravity','0 0 -4')
    ET.SubElement(root,'statistic',center='1 0 1',extent='155')
    visual=ET.SubElement(root,'visual')
    ET.SubElement(visual,'map',znear='0.0003',zfar='10')
    ET.SubElement(visual,'headlight',ambient='.4 .41 .45')
    key=root.find('keyframe/key');p=key.get('qpos').split();p[:2]=map(str,pts['W']);key.set('qpos',' '.join(p))
    world=root.find('worldbody')
    world.find('body').set('pos',fmt([*pts['W'],.793]))
    ET.SubElement(world,'camera',name='Survey',pos='0 0 213',fovy='40')
    ET.SubElement(world,'camera',name='Wake',pos='-55 2 1.65',xyaxes='-.37139 .92848 0 -.165 -.066 .984')
    ET.SubElement(world,'light',pos='-30 -20 75',dir='.3 .2 -1',directional='true',castshadow='false',diffuse='.38 .39 .42')
    def box(name,x,y,w,d,h,color,yaw=0,z=None):
        q=[math.cos(.5*yaw),0,0,math.sin(.5*yaw)]
        ET.SubElement(world,'geom',type='box',name=name,pos=fmt([x,y,h*.5 if z is None else z]),size=fmt([w*.5,d*.5,h*.5]),quat=fmt(q),rgba=color)
    # One continuous contact plane avoids duplicate constraint rows along seams.
    box('ground',1,.5,165,136,.5,'.17 .21 .25 1',z=-.25)
    for i,wall in enumerate(data['walls']):
        (x,y),(u,v)=wall['a'],wall['b']
        box(f"wall_{i}",(x+u)*.5,(y+v)*.5,math.hypot(u-x,v-y)+.05,data['wallwidth'],2.2,'.56 .65 .68 1',math.atan2(v-y,u-x))
    for i,p in enumerate(data['props']):
        box(f"fixed_{p['t']}_{i}",*[p[j] for j in ('x','y','w','d','h')],'.76 .39 .12 1' if p['t'] in ['crate','crane','arm'] else '.24 .34 .43 1')
    if not opened:box('gate',*[data['gate'][j] for j in ('x','y','w','d','h')],'.93 .17 .07 1')
    path='simulation/'+('open' if opened else 'closed')+'.xml'
    tree.write(path,encoding='utf-8')
    return path
def pose(m,d):
    visual=[]
    for body in ET.parse(src).findall('.//worldbody//body'):
        for geom in body.findall("geom[@class='visual']"):
            p=np.fromstring(geom.get('pos','0 0 0'),sep=' ')
            assert geom.get('quat','1 0 0 0')=='1 0 0 0'
            b=d.body(body.get('name'))
            visual.append(dict(tag=geom.get('mesh'),p=(b.xpos+b.xmat.reshape(3,3)@p).tolist(),q=b.xquat.tolist(),paint=geom.get('material','metal')))
    (ROOT/'maps/g1.json').write_text(json.dumps(visual,indent=1))
    print('G1 links',len(visual))
def test(opened):
    path=create(opened)
    m=mj.MjModel.from_xml_path(path);d=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,0);mj.mj_forward(m,d)
    if not opened:pose(m,d)
    mask=(m.geom_bodyid==0)&(m.geom_pos[:,2]>0)
    c=m.geom_pos[mask,:2]
    rot=d.geom_xmat[mask].reshape((-1,3,3))[:,:2,:2]
    half=m.geom_size[mask,:2]
    checks={}
    for edge in data['edges']:
        a,b=map(pts.get,edge)
        pathxy=np.linspace(a,b,int(math.dist(a,b)*10)+1)
        # Point-to-oriented-box distance in local coordinates.
        local=np.einsum('pni,nij->pnj',pathxy[:,None,:]-c,rot)
        dist=np.linalg.norm(np.maximum(0,abs(local)-half),axis=2).min()
        checks[edge]=round(float(dist),4)
    assert [e for e,v in checks.items() if v<=.55]==([] if opened else ['CF']),checks
    def distances(start):
        q=[(0,start,'')];out={}
        while q:
            n,k,s=heapq.heappop(q)
            if k in out:continue
            out[k]=(n,s+k)
            for e,v in checks.items():
                if k in e and v>.55:
                    t=e.replace(k,'')
                    heapq.heappush(q,(n+math.dist(pts[k],pts[t]),t,s+k))
        assert len(out)==len(pts)
        return out
    routes={k:distances(k) for k in pts}
    assert routes['C']['F'][0]==(45 if opened else 165)
    # Only test whether the unmodified position targets maintain a short stand.
    z=[]
    for i in range(1000):
        mj.mj_step(m,d)
        z.append(d.qpos[2])
    assert np.isfinite(d.qpos).all() and not d.warning.number.any()
    summary=dict(xml=path,geometry_count=m.ngeom,checked_clearance_m=checks,waypoints=len(routes),central_cargo=routes['C']['F'],wake_cargo=routes['W']['F'],standing=dict(seconds=d.time,minimum_pelvis_z=min(z),final_pelvis=d.qpos[:3].tolist(),drift=float(np.linalg.norm(d.qpos[:2]-pts['W'])),contacts=d.ncon))
    print(summary)
    return summary
result={'mujoco':mj.__version__,'gravity':4,'closed':test(False),'open':test(True)}
(ROOT/'maps/checks.json').write_text(json.dumps(result,indent=2))
