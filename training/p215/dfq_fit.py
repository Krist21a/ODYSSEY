"""Static geometry of the G1 Inspire DFQ right hand, URDF kinematics and original STL vertices."""
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, math, json
F=Path(__file__).resolve().parent
D=F/'DFQ'
O=F/'fit'
O.mkdir(exist_ok=True)
def R(a,i=2):
    c,s=math.cos(a),math.sin(a)
    A=np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
    return np.roll(A,(i,i),(0,1))
def rpy(a,b,c): return R(c,2)@R(b,1)@R(a,0)
def parse():
    u=ET.parse(D/'g1.urdf')
    def val(x,n):return np.fromstring(x.attrib[n],sep=' ')
    suite=[]
    for j in u.findall('joint'):
        if not j.attrib['name'].startswith('R_'):continue
        name=j.find('child').attrib['link']
        p=j.find('parent').attrib['link']
        l=u.find("link[@name='%s']"%name)
        mesh=D/l.find('collision/geometry/mesh').attrib['filename']
        dt=np.dtype([('normal','<3f4'),('vertex','<f4',(3,3)),('extra','<u2')])
        verts=np.unique(np.fromfile(mesh,dtype=dt,offset=84)['vertex'].reshape(-1,3),axis=0)
        suite.append((name,p,val(j.find('origin'),'xyz'),rpy(*val(j.find('origin'),'rpy')),0 if j.find('axis') is None else val(j.find('axis'),'xyz')[2],verts.astype(float)))
    return suite
parts=parse()
def expand(q):
    y,t,i,m,r,p=q
    return [0,y,t,t*1.6,t*2.4,i,i,m,m,r,r,p,p]
def pose(q,Q=np.eye(3),x=np.zeros(3),groups=parts):
    states={'right_wrist_yaw_link':(Q,x)}
    out=[]
    for a,(n,b,p,A,sg,v) in zip(expand(q),groups):
        Pa,px=states[b]
        U=Pa@A@R(a*sg,2)
        w=px+Pa@p
        states[n]=U,w
        out.append(v@U.T+w)
    return out
def show(q,Q=np.eye(3),x=np.zeros(3)):
    for k,v in enumerate(pose(q,Q,x)):
        print(k,len(v),parts[k][0],np.round(1000*v.min(0),1),np.round(1000*v.max(0),1))

import hand215 as h
import mujoco as mj
class Fixture:
    """Static independent hand pose for clearance only. No simulated state is updated."""
    def __init__(self):
        # Pose directly in an isolated FK scratch buffer for static mesh queries.
        # This is never an environment or rollout. No dynamics steps or motor commands.
        self.m,self.d,_,_,x,y=h.world()
        m=self.m
        self.w=m.body("right_wrist_yaw_link").id
        self.ids=np.array([m.geom('right_palm').id]+[m.geom('dex_'+n+'_'+str(i)).id for n in h.DIGITS for i in range(4 if n=='thumb' else 2)])
        self.pad=m.geom('cab_lever_pad').id
        self.cab(.0)
    def cab(self,a,door=.925):
        self.d.qpos[-2:]=door,a
        mj.mj_fwdPosition(self.m,self.d)
        self.padR=self.d.geom_xmat[self.pad].reshape(3,3).copy()
        self.padp=self.d.geom_xpos[self.pad].copy()
    def place(self,q,Q,x):
        d=self.d
        d.qpos[36:48]=expand(q)[1:]
        mj.mj_kinematics(self.m,d)
        A=self.padR@Q@d.xmat[self.w].reshape(3,3).T
        d.qpos[:3]=self.padp+self.padR@x+A@(d.qpos[:3]-d.xpos[self.w])
        oldQ=np.empty(9);mj.mju_quat2Mat(oldQ,d.qpos[3:7])
        mj.mju_mat2Quat(d.qpos[3:7],(A@oldQ.reshape(3,3)).ravel())
        mj.mj_fwdPosition(self.m,d)
    def mindist(self):
        dist=np.ones(len(self.ids))
        for ct in self.d.contact:
            if self.pad in ct.geom:
                g=ct.geom.sum()-self.pad
                dist[self.ids==g]=ct.dist
        return dist
    def actual(self):
        out=[]
        for ct in self.d.contact:
            if not any(g in self.ids for g in ct.geom):continue
            out.append([*[self.m.geom(g).name for g in ct.geom],round(ct.dist*1000,4),np.round(self.padR.T@(ct.pos-self.padp)*1000,2).tolist(),np.round(self.padR.T@ct.frame[:3],3).tolist()])
        return out
    def find(self,q,Q,x):
        q=np.array(q,dtype=float)
        lo=np.zeros(5);hi=np.array([.3,.51,.51,.51,.51]);lo[:]=.0
        for j in range(14):
            q[1:]=(lo+hi)/2
            self.place(q,Q,x);dist=self.mindist()
            v=np.r_[min(dist[1:5]),dist[5:].reshape(4,2).min(1)]
            lo=np.where(v>-.00001,q[1:],lo);hi=np.where(v>-.00001,hi,q[1:])
        return q

def evaluate(a,x,angles,q):
    Q=rpy(*angles)
    a.cab(0);q=a.find(q,Q,x)
    initial=a.actual()
    points=np.concatenate(pose(q,Q,x))
    pp=np.array([-.004,0,.104])
    def back(angle):
        return .112-np.max((points+pp)@R(angle,1)[0])
    return q,initial,[round(back(t)*1000,2) for t in [0,.262,.414,.46,.50,.545]]
def brief(a,x,angles,q):
    b,c,d=evaluate(a,x,angles,q)
    print('x',np.round(x,3),'q',np.round(b,4),'back',d,'pairs',[(p[1] if 'cab_' in p[0] else p[0],p[3][0],p[4][2]) for p in c])

def door_pose(pitch=0.,reach=.239,roll=-1.4):
    Q=rpy(roll,pitch,0)
    lo=np.zeros(4);hi=np.full(4,.75)
    for _ in range(16):
        q=np.r_[1.15,.13,(lo+hi)/2]
        p=pose(q,Q)
        x=np.array([v[:,0].max() for v in p[6::2]])
        lo=np.where(x>reach,q[2:],lo);hi=np.where(x>reach,hi,q[2:])
    return q,np.array([v[v[:,0].argmax()] for v in p[6::2]])

def sweep(a,x,Q,q,qopen):
    checks={}
    for phase in ['approach','close','rotate','release','withdraw']:
        rows=[]
        for u in np.linspace(0.,1.,31):
            if phase=='approach':angle=0.;shift=.100*(u-1);hand=qopen
            if phase=='close':angle=0.;shift=0.;hand=(1-u)*qopen+u*q
            if phase=='rotate':angle=.414*u;shift=0.;hand=q
            if phase=='release':angle=.414+(.545-.414)*u;shift=-.020*u;hand=(1-u)*q+u*qopen
            if phase=='withdraw':angle=.545;shift=-.020-.1*u;hand=qopen
            a.cab(angle);a.place(hand,Q,x+np.array([shift,0.,0.]))
            rows.append(dict(u=u,progress=angle,shift=shift,pairs=[p for p in a.actual() if p[0] and p[1]]))
        checks[phase]=rows
    return checks
def report_sweep(checks):
    for name,rows in checks.items():
        worst=min((p[2],p[0],p[1],r['u']) for r in rows for p in r['pairs']) if any(r['pairs'] for r in rows) else None
        print(name,worst)
def trial(x=np.array([-.195,-.061,-.020]),angles=(-np.pi/2,-.38,0),spread=(.05,.17),a=None):
    if a is None:a=Fixture()
    q,contacts,gaps=evaluate(a,x,angles,[1.29,0,0,0,0,0])
    qopen=np.r_[q[0],spread[0],[spread[1]]*4]
    checks=sweep(a,x,rpy(*angles),q,qopen)
    return dict(offset=x.tolist(),angles=angles,q=q.tolist(),qopen=qopen.tolist(),contacts=[p for p in contacts if p[0] and p[1]],back_gaps_mm=gaps,checks=checks)

def door_check(a):
    q,tip=door_pose()
    Q=rpy(-1.4,0.,0.)
    a.cab(0.,0.)
    target=a.d.geom_xpos[a.m.geom('cab_door_pad').id].copy()
    x=target-a.padp+np.array([-.004-.239+.00001,0,.043])
    rows=[]
    for t in np.linspace(.08,0.,33):
        a.place(q,Q,x-np.array([t,0.,0.]))
        rows.append(dict(approach=t,touches=[p for p in a.actual() if p[0] and p[1]]))
    return dict(q=q.tolist(),wrist_angles=[-1.4,0,0],wrist_offset_from_face=[-.239,0,.043],tip=tip.tolist(),samples=rows)

def scan(a):
    candidates=[]
    for pitch in np.arange(-.55,-.20,.025):
        for dx in np.arange(-.203,-.184,.002):
            for zg in np.arange(-.003,.0031,.001):
                z=-.025-.177*(math.sin(-pitch)-math.sin(.38))+zg
                x=np.array([dx,-.061,z]);Q=rpy(-np.pi/2,pitch,0.)
                q=a.find([1.29,0.,0.,0.,0.,0.],Q,x)
                c=[p for p in a.actual() if p[0] and p[1]]
                if len(c)!=5 or not all(p[0]=='cab_lever_pad' for p in c):continue
                if any(p[2]<-.1 for p in c):continue
                n=np.array([p[4] for p in c])
                if not (n[0,2]<-.86 and n[1:,2].min()>.85 and np.max(n[1:]@n[0])<-.83):continue
                if not (.06<q[1]<.21 and min(q[2:])>.09 and max(q[2:])<.37):continue
                pts=np.concatenate(pose(q,Q,x)[6::2])+[-.004,0,.104]
                bk=.112-np.max(pts@R(.545,1)[0])
                if bk<-.016:continue
                score=-n[1:,0].mean()*3.-abs(n[0,0])+.06*min(15,1000*bk)+np.min(q[2:])*.30
                candidates.append(dict(score=score,offset=x.tolist(),pitch=pitch,q=q.tolist(),contacts=c,back=bk))
    return sorted(candidates,key=lambda r:-r['score'])

def run():
    a=Fixture()
    rows=scan(a)
    (O/'scan.json').write_text(json.dumps(rows,indent=1))
    door=door_check(a)
    assert not any(row['touches'] for row in door['samples'][:-1])
    assert len(door['samples'][-1]['touches'])==4
    (O/'door.json').write_text(json.dumps(door,indent=1))
    goals=[('wrap',trial(a=a))]
    for label,idx in [('front',0),('front_alt',1)]:
        row=rows[idx]
        goals.append((label,trial(x=np.array(row['offset']),angles=(-np.pi/2,row['pitch'],0.),spread=(row['q'][1]-.05,min(row['q'][2:])-.12),a=a)))
    for label,record in goals:
        checks=record['checks']
        assert all(len(s['pairs'])==5 for s in checks['rotate'])
        assert all(all(p[0]=='cab_lever_pad' and -0.012<p[2]<0 for p in row['pairs']) for rows in checks.values() for row in rows)
        assert not any(row['pairs'] for rows in [checks['approach'],checks['withdraw']] for row in rows)
        (O/(label+'.json')).write_text(json.dumps(record,indent=1))
        print(label,record['offset'],record['angles'],record['q'],record['back_gaps_mm'])
    print('tested',len(np.arange(-.55,-.20,.025))*len(np.arange(-.203,-.184,.002))*len(np.arange(-.003,.0031,.001)),'retained',len(rows))
if __name__=='__main__':run()

