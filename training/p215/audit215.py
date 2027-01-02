"""Independent 500 Hz control-tape audit for the G1 cabinet. No state playback.
All sources are read-only. Results go to checks/. See checks/protocol.json.
"""
from pathlib import Path
import argparse,csv,json,sys,hashlib,math,itertools
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

HERE=Path(__file__).resolve().parent
T=HERE.parent
BASE=T/'p214'/'run'/'take.npz'
OUT=HERE/'checks'
sys.path[:0]=[str(HERE),str(T)]
CENTER=math.atan(.015/.056)
POST=10   # 20 ms of sustained grip strictly before and after crossing
DT=.002
FMIN=.065
FINGERS=("thumb","index","middle","ring","little")
PROTOCOL=dict(
    sampling='One measured contact set per 2 ms step, before any post-step forward kinematics. Thresholds fixed for both tapes.',
    over_center_rad=CENTER,pre_and_post_min_samples=POST,
    over_center='First forward passage of the gravitational barrier atan(0.015/0.056), fixed cabinet geometry. Same thumb partner must meet P214 positive-forward-work pinch criteria without a break and stay loaded for >=20 ms strictly before and >=20 ms strictly after the crossing tick. Separately measure .414 rad and 140 ms interlock.',
    five_digits='Each of the five summed normal loads on the paddle >=0.065 N simultaneously. Also report longest contiguous streak, simultaneous span during strict thumb opposition and which fingers are loaded at the crossing. This alone does not establish force closure.',
    angles='Palm +X elevation about the world +Y hinge (atan2(-z,x)), unwrapped. Also record actual roll/pitch/yaw joint changes. Wrist and lever positions are from the same pre-step kinematics at each contact sample, matching the forces. Joint values and crossing angles are post-step.',
    task='Interlock power, release, stance, <=20 N peak/2.5 N s impulse on lever, incidental hand-cabinet <=1 N, no non-hand cabinet contact exceeding 1 N. Strict additionally requires over-center grip.',
    units='m, rad, s, N, N s and J. Times since dynamics reset.',
    dfq='Check the six right DFQ URDF mimic multipliers and corresponding MuJoCo joint equalities without allowing body welds. Velocity, effort, soft mimic and angle excursions are model-fidelity diagnostics, not part of the contact task score.',
    loaded_digit_N=FMIN,max_normal_dot=-.8,min_contact_span_m=.003,min_axial_alignment=.65,
    pinch_min_contiguous_samples=25,pinch_min_net_progress_rad=.010,
    pinch='Distinct digits simultaneously loaded on the lever control. Require opposing normals and normals pointing toward one another along the contact chord. Strong evidence additionally requires >=50 ms uninterrupted on one pair, net advance >=0.010 rad and positive mechanical work by those digits in that interval. Report thumb pair separately. Multiple contacts on one side do not qualify.',
    separate_assist='Report a distinct third digit doing positive forward work while an opposing pair is held. A net-driving pair and an assisting finger may coexist. Strong assisted motion uses the same 50 ms and .01 rad thresholds.',
    faces='Contact point and inward normal additionally expressed in the target geom frame. An opposed-face tag checks opposite outer sides on the same principal axis separately from the main chord test.',
    work='Sum of measured contact wrenches from the loaded pair projected on the physical hinge, integrated against measured forward angular displacement. Excludes palm, other digits and gravity. Positive work is necessary here but not proof of force closure.',
    aggregate_face='Second, controller-compatible metric. Sum thumb contacts against the underside and other finger contacts on top of the original pad with |z|>0.037 m, |nz|>0.80. Require both sums >0.065 N. Pooled load may include changes of partner, and does not suffice for the strict pinch test.',
    release='All cabinet-to-hand contacts absent for final 1 s and wrist origins >55 mm behind cabinet origin. Require positive separation, reporting raw mj_geomDistance and a second conservative certificate from nonoverlapping enclosing world AABBs. A lower bound above 1 micrometre is sufficient when raw GJK returns zero. Preserve the raw criterion separately.',
    stability='Free base, no fall (z >=.58 m, tilt <=.78 rad), final 50 control samples bilateral support >=96%, max horizontal speed <.085 m/s and tilt <.15 rad.',
    power='P116 interlock. Door contact and lever contact each need >=0.065 N, >=0.001 N s and >=4 ms. Lever contact gated by door opening >=.55 rad. Demand 70 successive samples with opening >=.55 rad, lever >=.414 rad and speed <.45 rad/s.',
    load='Peak and impulse use sum of positive contact normal forces per physics tick, including opposing grip forces; not their cancelling vector resultant.',
    limits='This measures an object fixed to a hinge, not retention of a free object. No grasp claim based solely on an electrical latch or contact count.')
def dump(p,x):
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist()),encoding='utf8')
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(p,cols,rows):
    with p.open('w',encoding='utf8',newline='') as fp:
        w=csv.writer(fp);w.writerow(cols);w.writerows(rows)
def dex(c,baseline):
    if baseline:
        from p214.hand214 import world
    else:
        from hand215 import world
    m,d,*_=world(case=c)
    return m,d

def dfq_model(m):
    # Read the source independently of the import implementation.
    path=HERE/'DFQ'/'g1.urdf'
    root=ET.parse(path).getroot()
    joints=[j for j in root.findall('joint')
            if j.get('type')=='revolute' and j.get('name').startswith('R_')]
    assert len(joints)==12
    labels=[j.get('name') for j in joints]
    ids=[int(np.flatnonzero(m.jnt_qposadr==a)[0]) for a in range(36,48)]
    assert np.array_equal(m.jnt_dofadr[ids],np.arange(35,47))
    assert m.neq==6 and (m.eq_type==mj.mjtEq.mjEQ_JOINT).all() and m.eq_active0.all()
    links=[];active=[]
    for i,j in enumerate(joints):
        rel=j.find('mimic')
        if rel is None:
            active.append(ids[i]);continue
        parent=labels.index(rel.get('joint'))
        mul=float(rel.get('multiplier','1'));offset=float(rel.get('offset','0'))
        eq=np.flatnonzero((m.eq_obj1id==ids[i])&(m.eq_obj2id==ids[parent]))
        assert len(eq)==1 and np.allclose(m.eq_data[eq[0],:5],[offset,mul,0.,0.,0.]),(j.get('name'),eq)
        links.append([i,parent,mul,offset])
    assert len(links)==6 and sorted(active)==sorted(m.actuator_trnid[29:,0])
    limits=np.array([[float(j.find('limit').get(k)) for k in ['lower','upper','velocity','effort']] for j in joints])
    assert [m.joint(i).name for i in ids]==labels and np.allclose(m.jnt_range[ids],limits[:,:2])
    for i,j in zip(ids,joints):
        assert np.allclose(m.jnt_axis[i],np.fromstring(j.find('axis').get('xyz'),sep=' '))
    # Independently compose fixed-frame URDF RPY. MuJoCo uses quaternions for link frames.
    errors=[]
    for j in [root.find("joint[@name='R_base_link_joint']")]+joints:
        name=j.find('child').get('link');b=m.body(name)
        assert m.body(m.body_parentid[b.id]).name==j.find('parent').get('link')
        el=root.find("link[@name='%s']"%name)
        xyz=np.fromstring(j.find('origin').get('xyz'),sep=' ')
        rpy=np.fromstring(j.find('origin').get('rpy'),sep=' ')
        a,beta,c=np.cos(rpy);x,y,z=np.sin(rpy)
        target=np.array([[c,-z,0],[z,c,0],[0,0,1]])@np.array([[beta,0,y],[0,1,0],[-y,0,beta]])@np.array([[1,0,0],[0,a,-x],[0,x,a]])
        mat=np.empty(9);mj.mju_quat2Mat(mat,b.quat)
        errors.append([np.max(abs(xyz-b.pos)),np.max(abs(target-mat.reshape(3,3))),
                       abs(float(el.find('inertial/mass').get('value'))-m.body_mass[b.id])])
    assert np.max(errors)<1e-7,errors
    return dict(urdf_sha256=sha(path),names=labels,mimic=links,urdf_limits=limits,
                body_count=len(errors),max_position_rotation_mass_errors=np.max(errors,axis=0),
                compiled_limits=m.jnt_range[ids],sim_names=[m.joint(i).name for i in ids],
                actuator_map=[ids.index(j) for j in m.actuator_trnid[29:,0]])

def dfq_measure(info,angles,rates,effort,u):
    lim=info['urdf_limits'];ix=info['actuator_map']
    deviations=np.array([angles[:,i]-angles[:,p]*mul-off for i,p,mul,off in info['mimic']])
    return dict(info,
                peak_rate=np.abs(rates).max(0),peak_rate_rad_s=np.abs(rates).max(),
                any_velocity_over_s=DT*np.any(abs(rates)>lim[:,2]+1e-8,axis=1).sum(),
                peak_goal_rate_rad_s=abs(np.diff(u[::10,29:],axis=0)).max()/(DT*10),
                peak_2ms_goal_change_rad=abs(np.diff(u[:,29:],axis=0)).max(),
                peak_motor_torque_Nm=abs(effort).max(0),any_torque_over_s=DT*np.any(abs(effort)>lim[ix,3]+1e-8,axis=1).sum(),
                mimic_max_error_rad=abs(deviations).max(1),mimic_rms_error_rad=np.sqrt((deviations**2).mean(1)),
                limit_peak_error_rad=np.maximum(0,np.maximum(lim[:,0]-angles,angles-lim[:,1]).max(0)))
def digit(m,i):
    name=m.geom(i).name
    if not (m.geom_contype[i] or m.geom_conaffinity[i]):return None
    if name in ('left_palm','right_palm'):return 'palm'
    if name.startswith('dex_'):
        part=name.split('_')[1]
        assert part in FINGERS,name
        return part
    return None

class Interlock:
    def __init__(self):
        self.ticks=np.zeros(2,int);self.imp=np.zeros(2);self.hold=self.longest=0
        self.events={}
    def step(self,i,door,angle,speed,fd,fl):
        E=self.events
        def load(k,f,name):
            if f<FMIN:return
            self.imp[k]+=f*DT;self.ticks[k]+=1
            if self.imp[k]>=.001 and self.ticks[k]>=2:E.setdefault(name,i*DT)
        load(0,fd,'door_touch_s')
        if door>=.55 and 'door_touch_s' in E:
            E.setdefault('door_open_s',i*DT)
            load(1,fl,'lever_touch_s')
        ok=('lever_touch_s' in E and door>=.55 and angle>=.414 and abs(speed)<.45)
        self.hold=self.hold+1 if ok else 0;self.longest=max(self.longest,self.hold)
        if self.hold>=70:E.setdefault('power_s',i*DT)

def opposition(x,y):
    # x=(digit,point,inward_normal,normal_force); both normals act on the object.
    if x[0]==y[0] or 'palm' in (x[0],y[0]) or min(x[3],y[3])<FMIN:return None
    a=x[2];b=y[2];dot=float(a@b)
    if dot>-.8:return None
    v=y[1]-x[1];span=float(np.linalg.norm(v))
    if span<.003:return None
    ax=min(float(a@v),float(-b@v))/span
    if ax<.65:return None
    return min(x[3],y[3]),dot,ax,span
def logic_tests():
    n=np.array([1.,0,0]);o=np.zeros(3)
    a=('thumb',o,n,.8)
    assert opposition(a,('index',n*.018,-n,.9))
    for other in [('thumb',n*.018,-n,.9),('palm',n*.018,-n,.9),('index',n*.018,n,.9),('index',-n*.018,-n,.9),('index',np.roll(n,1)*.018,-n,.9),('index',n*.018,-n,.001)]:
        assert opposition(a,other) is None
    g=Interlock()
    for k in range(1,201):g.step(k,.9,.52,.0,0.,1.)
    assert not g.events
    g.step(201,.9,.0,.0,1.,0.);g.step(202,.9,.0,.0,1.,0.)
    g.step(203,.9,.0,.0,0.,1.);g.step(204,.9,.0,.0,0.,1.)
    for k in range(205,274):g.step(k,.9,.5,.0,0.,0.)
    assert 'power_s' not in g.events
    g.step(274,.9,.5,.46,0.,0.)
    for k in range(275,344):g.step(k,.9,.5,.0,0.,0.)
    assert 'power_s' not in g.events
    g.step(344,.9,.5,.0,0.,0.)
    assert g.events['power_s']==344*DT
    # Test a 25-tick loaded interval that really straddles passage; a load gap or a short ending fails.
    trace=np.linspace(.1,.42,51)
    valid=dict(pair="index + thumb",qualifies=True,start_s=12*DT,end_s=40*DT)
    assert crossing(trace,[valid],.26)['held']
    for x in [dict(valid,end_s=34*DT),dict(valid,start_s=16*DT),dict(valid,qualifies=False),dict(valid,pair='index + ring')]:
        assert not crossing(trace,[x],.26)['held']
    assert not crossing(trace,[dict(valid,end_s=25*DT),dict(valid,start_s=26*DT)],.26)['held']
    assert not crossing(trace,[valid],.52)['held']

def blocks(evidence):
    bypair={}
    for row in evidence:bypair.setdefault(row[0],[]).append(row)
    out=[]
    for pair,seq in bypair.items():
        for _,group in itertools.groupby(enumerate(seq),lambda p:p[1][1]-p[0]):
            a=[v for _,v in group]
            work=sum(max(v[8],0)*max(v[3]-v[2],0) for v in a)
            turn=a[-1][3]-a[0][2]
            signed=sum(v[8]*(v[3]-v[2]) for v in a)
            assist={s:sum(max(x[3]-x[2],0)*max(x[9].get(s,0.),0.) for x in a) for s in FINGERS}
            assist={s:w for s,w in assist.items() if w>0}
            all_forward=sum(max(v[8]+sum(v[9].values()),0)*max(v[3]-v[2],0) for v in a)
            opposing_faces=sorted({v[10] for v in a if v[10]})
            out.append(dict(pair=pair,start_s=a[0][1]*DT,end_s=a[-1][1]*DT,duration_s=len(a)*DT,
                min_weak_normal_N=min(v[4] for v in a),mean_weak_normal_N=np.mean([v[4] for v in a]),
                max_dot=max(v[5] for v in a),min_alignment=min(v[6] for v in a),
                min_span_m=min(v[7] for v in a),start_rad=a[0][2],end_rad=a[-1][3],
                net_advance_rad=turn,positive_forward_work_J=work,signed_work_J=signed,other_digits_positive_J=assist,
                assisted=bool(assist and all_forward>0 and len(a)>=25 and turn>=.01),all_digits_positive_J=all_forward,
                opposing_faces=opposing_faces,opposite_face_samples=sum(bool(v[10]) for v in a),qualifies=len(a)>=25 and turn>=.01 and work>0))
    return sorted(out,key=lambda v:(-v['duration_s'],v['start_s']))

def runs(mask):
    edges=np.diff(np.r_[0,np.asarray(mask,dtype=int),0])
    return [(int(s),int(e)) for s,e in zip(np.flatnonzero(edges>0),np.flatnonzero(edges<0))]

def gap_lower_bound(m,d,hand_ids,item_ids):
    # Each local geometry AABB encloses the corresponding convex shape. Transformation
    # of its eight corners to world coordinates gives centre R c+t, half-size |R| h.
    ids=hand_ids+item_ids;split=len(hand_ids)
    a=m.geom_aabb[ids]
    R=d.geom_xmat[ids].reshape(-1,3,3)
    center=d.geom_xpos[ids]+np.einsum('ijk,ik->ij',R,a[:,:3])
    extent=np.einsum('ijk,ik->ij',np.abs(R),a[:,3:])
    gaps=np.abs(center[:split,None,:]-center[None,split:,:])-extent[:split,None,:]-extent[None,split:,:]
    return np.linalg.norm(np.maximum(gaps,0.),axis=2).min()

def crossing(angle,seq,threshold):
    ids=np.flatnonzero((angle[1:]>=threshold)&(angle[:-1]<threshold))+1
    t=int(ids[0]) if len(ids) else None
    choices=[]
    if t is not None:
        for x in seq:
            if 'thumb' not in x['pair']:continue
            a,b=round(x['start_s']/DT),round(x['end_s']/DT)
            if a<=t<=b:
                choices.append(dict(pair=x['pair'],pre_s=(t-a)*DT,post_s=(b-t)*DT,
                    start_s=x['start_s'],end_s=x['end_s'],qualifies=x['qualifies'],
                    held=bool(x['qualifies'] and min(t-a,b-t)>=POST)))
    choices.sort(key=lambda x:(x['held'],x['qualifies'],x['post_s'],x['pre_s']),reverse=True)
    return dict(rad=threshold,tick=t,time_s=None if t is None else t*DT,forward_crossings=len(ids),
        held=bool(choices and choices[0]['held']),pair=choices[0]['pair'] if choices else None,
        post_s=choices[0]['post_s'] if choices else 0.,at_cross=choices)
def follow(kin,f,first,last):
    a,b=kin[first],kin[last]
    dp=b[3:6]-a[3:6];dw=b[:3]-a[:3]
    return dict(start_s=first*DT,end_s=last*DT,lever_deg=np.rad2deg(f[last,3]-f[first,3]),
        palm_pitch_deg=np.rad2deg(b[6]-a[6]),wrist_joints_delta_deg=np.rad2deg(b[7:10]-a[7:10]),
        wrist_delta_mm=dw*1000,pad_delta_mm=dp*1000,
        wrist_projected_mm=float(dw@dp)/max(1e-9,np.linalg.norm(dp))*1000,
        thumb_oppose_delta_deg=np.rad2deg(b[10]-a[10]),thumb_oppose_start_deg=np.rad2deg(a[10]),
        thumb_oppose_end_deg=np.rad2deg(b[10]),base_delta_mm=1000*(b[11:14]-a[11:14]))
def audit(src,name,baseline=False):
    src=Path(src)
    p=OUT/name;p.mkdir(exist_ok=True,parents=True)
    z=dict(np.load(src))
    c=json.loads(str(z['scenario'])) if 'scenario' in z else json.loads(str(np.load(BASE)['scenario']))
    m,d=dex(c,baseline)
    assert m.nu==(39 if baseline else 35)
    assert np.allclose(m.body('lever').ipos,[-.015,0,.056])
    assert m.opt.timestep==DT and m.jnt_type[0]==mj.mjtJoint.mjJNT_FREE
    if baseline:assert not m.neq
    else:dfq=dfq_model(m)
    floor=m.geom('floor').id
    fgeom=np.full(m.ngeom,-1,int)
    for i,side in enumerate(('left','right')):
        fgeom[m.geom_bodyid==m.body(side+'_ankle_roll_link').id]=i
    cab={i for i in range(m.ngeom) if m.geom(i).name.startswith('cab_')}
    hands={i:digit(m,i) for i in range(m.ngeom) if digit(m,i) is not None}
    doors={m.geom(k).id for k in ('cab_door','cab_door_pad','cab_lip')}
    levers={m.geom('cab_lever_pad').id}
    l=m.joint('lever').id;doorq=m.joint('door').qposadr[0]
    lq=m.jnt_qposadr[l];lv=m.jnt_dofadr[l]
    assert not np.any(np.isin(m.actuator_trnid[:,0],[l,m.joint('door').id]))
    wrist=[m.body(s+'_wrist_yaw_link').id for s in ('left','right')]
    u=z['ctrl2'];n=len(u)
    assert u.shape[1]==m.nu and (n-1)%10==0
    if 'time2' in z:np.testing.assert_allclose(z['time2'],DT*np.arange(n),atol=1e-8,rtol=0.)
    if 'time' in z:np.testing.assert_allclose(z['time'],.02*np.arange((n-1)//10+1),atol=1e-8,rtol=0.)
    assert z['qpos'].shape==((n-1)//10+1,m.nq)
    assert z['qvel'].shape==((n-1)//10+1,m.nv)
    assert np.isfinite(u).all()
    observed=np.zeros((n,10));evidence=[];contacts=[];loaded={};bad={};other=[];grip=np.zeros((n,5));power=np.zeros((n,2),bool)
    interlock=Interlock();w=np.zeros(6);err=np.zeros(2);maxdepth=0.;any_ext=False
    max_tau_error=0.;jt_buf=np.empty(m.nv)
    max_tilt=0.;min_z=100.;tail=[];finalgap=.5;spare=mj.MjData(m);faces=np.zeros((n,2));workload=np.zeros((n,5));pairload=np.zeros((n,4))
    kin=np.empty((n,14));pad=m.geom('cab_lever_pad').id
    rj=np.array([m.joint('right_wrist_'+j+'_joint').qposadr[0] for j in ('roll','pitch','yaw')])
    oj=None if baseline else 36
    hand_q=np.empty((n,10 if baseline else 12));hand_v=np.empty_like(hand_q)
    motor=np.empty((n,m.nu-29))
    com=np.empty((n,3));support=np.zeros((n,2));pelvis=m.body('pelvis').id
    self_load=np.zeros(n);self_depth=0.;boxgap=math.inf
    body_contact=np.zeros(n);body_rows=[];body_pairs={}
    for k in range(n):
        prev=float(d.qpos[lq]);fd=fl=total=0.;fs=[False,False];forces={};torque={};seen=[];touch=False
        if k:
            d.ctrl[:]=u[k];mj.mj_step(m,d)
        any_ext=any_ext or bool(d.xfrc_applied.any() or d.qfrc_applied.any())
        if d.warning.number.any() or abs(d.time-k*DT)>1e-8:raise RuntimeError(('Integrator',k,d.time,d.warning.number))
        q=d.qpos;v=d.qvel
        hand_q[k]=q[36:-2];hand_v[k]=v[35:-2];motor[k]=d.actuator_force[29:]
        com[k]=d.subtree_com[pelvis]
        if not baseline:assert d.eq_active.all()
        kin[k,:3]=d.xpos[wrist[1]];kin[k,3:6]=d.geom_xpos[pad]
        R=d.xmat[wrist[1]]
        kin[k,6]=math.atan2(-R[6],R[0]);kin[k,7:10]=q[rj];kin[k,10]=0. if baseline else q[oj]
        kin[k,11:14]=q[:3]
        for j,ct in enumerate(d.contact):
            g1,g2=ct.geom
            if floor in (g1,g2):
                h=fgeom[g2 if g1==floor else g1]
                if h>=0:
                    fs[h]=True
                    mj.mj_contactForce(m,d,j,w)
                    support[k,h]+=max(w[0],0)
                continue
            if g1 in hands and g2 in hands:
                mj.mj_contactForce(m,d,j,w)
                self_load[k]+=max(w[0],0.)
                self_depth=max(self_depth,-ct.dist)
            elif (g1 in hands or g2 in hands) and not (g1 in cab or g2 in cab):
                h,b=(g1,g2) if g1 in hands else (g2,g1)
                mj.mj_contactForce(m,d,j,w)
                fn=max(w[0],0.);body_contact[k]+=fn
                src_geom=m.geom(h).name;dst_body=m.body(m.geom_bodyid[b]).name
                body_rows.append((k,k*DT,src_geom,dst_body,fn,ct.dist))
                key=src_geom+' / '+dst_body
                pair=body_pairs.setdefault(key,dict(peak_N=0.,peak_s=None,impulse_Ns=0.))
                if fn>pair['peak_N']:pair.update(peak_N=fn,peak_s=DT*k)
                pair['impulse_Ns']+=fn*DT
            if g1 in cab and g2 not in cab:target,hand,sign=g1,g2,-1
            elif g2 in cab and g1 not in cab:target,hand,sign=g2,g1,1
            else:continue
            mj.mj_contactForce(m,d,j,w)
            fn=max(0.,w[0]);maxdepth=max(maxdepth,-ct.dist)
            if hand not in hands:
                key=m.body(m.geom_bodyid[hand]).name+' / '+m.geom(target).name
                bad[key]=max(fn,bad.get(key,0.));continue
            touch=True;total+=fn
            if target in doors:fd+=fn
            if target not in levers:
                if target not in doors:other.append((k,k*DT,m.geom(hand).name,m.geom(target).name,fn,ct.dist))
                continue
            fl+=fn;finger=hands[hand];point=ct.pos.copy()
            basis=ct.frame.reshape(3,3)
            inward=sign*basis[0];force=sign*(w[:3]@basis)
            Tj=float(d.xaxis[l]@(np.cross(point-d.xanchor[l],force)+sign*(w[3:]@basis)))
            # Validate sign and moment against MuJoCo's independent J.T @ lambda at this contact.
            ef=int(ct.efc_address)
            if ef>=0:
                nc=2*(ct.dim-1) if d.efc_type[ef]==mj.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL else ct.dim
                select=np.zeros(d.nefc);select[ef:ef+nc]=d.efc_force[ef:ef+nc]
                mj.mj_mulJacTVec(m,d,jt_buf,select)
                max_tau_error=max(max_tau_error,abs(Tj-jt_buf[lv]))
            torque[finger]=torque.get(finger,0.)+Tj
            forces[finger]=forces.get(finger,0.)+fn
            R=d.geom_xmat[target].reshape(3,3)
            local=(point-d.geom_xpos[target])@R;nin=inward@R
            axis=int(np.argmax(abs(nin)))
            face=''
            if abs(nin[axis])>=.75 and local[axis]*(-np.sign(nin[axis]))>=m.geom_size[target,axis]*.8:
                face=('+' if local[axis]>0 else '-')+'xyz'[axis]
            seen.append((finger,point,inward,fn,face))
            contacts.append((k,k*DT,finger,m.geom(hand).name,m.geom(target).name,*point,*inward,fn,Tj,ct.dist,*local,*nin,face))
            if finger in FINGERS:
                h=FINGERS.index(finger)
                grip[k,h]+=fn;workload[k,h]+=Tj
                if abs(local[2])>.037 and abs(nin[2])>.8:
                    if h and local[2]>0:faces[k,1]+=fn
                    if not h and local[2]<0:faces[k,0]+=fn
        a=float(q[lq]);door=float(q[doorq])
        if k:interlock.step(k,door,a,v[lv],fd,fl)
        power[k]=['door_open_s' in interlock.events,'power_s' in interlock.events]
        for finger,F in forces.items():
            g=loaded.setdefault(finger,dict(peak_N=0.,impulse_Ns=0.,samples=0,first_s=None,last_s=None))
            g['peak_N']=max(g['peak_N'],F);g['impulse_Ns']+=F*DT
            if F>=FMIN:
                g['samples']+=1;g['last_s']=k*DT
                if g['first_s'] is None:g['first_s']=k*DT
        pairs={}
        for x,y in itertools.combinations(seen,2):
            ev=opposition(x,y)
            if ev is None:continue
            pair=tuple(sorted((x[0],y[0])))
            face=(x[4][1] if x[4] and y[4] and x[4][0]!=y[4][0] and x[4][1]==y[4][1] else '')
            if pair not in pairs or ev[0]>pairs[pair][0][0]:pairs[pair]=(ev,face)
        for (a0,b0),(ev,face) in pairs.items():
            if 'thumb' in (a0,b0):
                second=b0 if a0=='thumb' else a0
                pairload[k,FINGERS.index(second)-1]=ev[0]
            assist={s:t for s,t in torque.items() if s not in (a0,b0,'palm') and forces[s]>=FMIN}
            evidence.append((a0+' + '+b0,k,prev,a,*ev,torque[a0]+torque[b0],assist,face))
        tilt=2*math.asin(min(1.,math.hypot(q[4],q[5])))
        max_tilt=max(max_tilt,tilt);min_z=min(min_z,q[2])
        observed[k]=fd,fl,door,a,v[lv],total,sum(F>=FMIN for F in forces.values()),bool(pairs),a-prev,touch
        if k%10==0:
            err=np.maximum(err,[np.max(abs(q-z['qpos'][k//10])),np.max(abs(v-z['qvel'][k//10]))])
            if k>=n-500:
                # Evaluate post-step world positions only on a scratch copy.
                scratch=spare;scratch.qpos[:]=q;mj.mj_fwdPosition(m,scratch)
                tail.append((tilt,all(fs),np.linalg.norm(v[:2]),m.body('cabinet').pos[0]-scratch.xpos[wrist,0].max()))
                boxgap=min(boxgap,gap_lower_bound(m,scratch,list(hands),list(levers|doors)))
                for hand in hands:
                    for item in levers|doors:
                        finalgap=min(finalgap,mj.mj_geomDistance(m,scratch,int(hand),int(item),.5,None))
    assert not any_ext
    assert np.all(np.isfinite(observed)) and np.isfinite(err).all()
    f=observed
    seq=blocks(evidence)
    opposed=f[:,7]>0;multi=f[:,6]>1
    stand=np.array(tail);travel=np.maximum(f[:,8],0.)
    stable=bool(len(tail)==50 and stand[:,0].max()<.15 and stand[:,1].mean()>=.96 and stand[:,2].max()<.085)
    fall=bool(min_z<.58 or max_tilt>.78)
    rawclear=bool(not f[-500:,9].any() and stand[:,3].min()>.055 and finalgap>0.)
    clear=bool(rawclear or (not f[-500:,9].any() and stand[:,3].min()>.055 and boxgap>1e-6))
    passed=bool('power_s' in interlock.events and stable and not fall and clear)
    misc=f[:,5]-f[:,0]-f[:,1]
    aux={s:float(max(v[4] for v in other if v[3]==s)) for s in sorted(set(v[3] for v in other))}
    excursion=np.split(np.rad2deg(np.ptp(hand_q,axis=0)),np.arange(hand_q.shape[1]-8,hand_q.shape[1],2))

    both=faces.min(1)>FMIN
    bouts=runs(both)
    pooled=dict(contact_s=DT*both.sum(),longest_s=DT*max((b-a for a,b in bouts),default=0),forward_rad=travel[both].sum(),
                periods=[dict(start=a*DT,duration_s=(b-a)*DT,forward_rad=travel[a:b].sum()) for a,b in bouts])
    thumb_dose={}
    for thresh in (.065,.1,.25,.5,1.):
        thumb_dose[str(thresh)]={s:dict(total_s=DT*(pairload[:,h]>=thresh).sum(),
            longest_s=DT*max((b-a for a,b in runs(pairload[:,h]>=thresh)),default=0)) for h,s in enumerate(FINGERS[1:])}
    metrics=dict(tape=src.name,sha256=sha(src),seed=c.get('seed'),mj=mj.__version__,dt_s=DT,
        ticks=n-1,qpos_max_error=err[0],qvel_max_error=err[1],nu=m.nu,max_depth_mm=maxdepth*1000,
        aggregate_faces=pooled,thumb_opposed_dispersion=thumb_dose,
        per_digit_work_J=dict(zip(FINGERS,f[:,8]@workload)),
        hinge_torque_JT_max_error_Nm=max_tau_error,
        finger_excursion_deg=dict(zip(FINGERS,excursion)),
        unintended_peak_N=float(max(misc.max(),0)),unintended_impulse_Ns=DT*np.sum(np.maximum(misc,0)),
        unintended_by_geom_max_single_N=aux,unintended_peak_s=float(misc.argmax()*DT) if misc.max()>1.e-8 else None,
        events=interlock.events,longest_interlock_samples=interlock.longest,door_peak_N=f[:,0].max(),lever_peak_N=f[:,1].max(),
        lever_impulse_Ns=DT*f[:,1].sum(),all_hand_peak_N=f[:,5].max(),outside_hand_peak_N=bad,per_digit=loaded,
        total_opposed_s=DT*opposed.sum(),same_side_or_unconfirmed_multidigit_s=DT*np.sum(multi&~opposed),
        opposed_forward_s=DT*np.sum(opposed&(f[:,4]>.02)),opposed_advance_rad=travel[opposed].sum(),total_advance_rad=travel.sum(),
        intervals=seq,verified_assisted=any(i['assisted'] for i in seq),
        verified_pinch=any(i['qualifies'] for i in seq),verified_thumb_pinch=any(i['qualifies'] and 'thumb' in i['pair'] for i in seq),
        min_base_m=min_z,max_tilt_rad=max_tilt,final_wrist_margin_m=stand[:,3].min(),final_min_gap_m=finalgap,clear_raw=rawclear,final_aabb_lower_bound_m=boxgap,
        final_bilateral_fraction=stand[:,1].mean(),final_max_base_speed=stand[:,2].max(),final_max_tilt_rad=stand[:,0].max(),
        fall=fall,stable=stable,clear=clear,powered_stable=passed,inside_load_budget=bool(f[:,1].max()<=20 and DT*f[:,1].sum()<=2.5))
    for key,data in [('contacts2',f[:,:2]),('device2',f[:,2:4]),('power2',power),('grip2',grip)]:
        if key in z:metrics[key+'_max_error']=float(np.max(abs(data.astype(float)-z[key]))) if z[key].shape==data.shape else None
    kin[:,6]=np.unwrap(kin[:,6])
    center=crossing(f[:,3],seq,CENTER);electrical=crossing(f[:,3],seq,.414)
    idx=center['tick'];counts=(grip>=FMIN).sum(1)
    at_center=[] if idx is None else [g for j,g in enumerate(FINGERS) if grip[idx,j]>=FMIN]
    five=counts==5;mask=((pairload>=FMIN)@np.array([1,2,4,8])).astype(np.uint8)
    spans=runs(five);total_loaded=np.any(grip>=FMIN,axis=0)
    wrist_info={};loaded_ticks=np.flatnonzero(grip.max(1)>=FMIN)
    if len(loaded_ticks):
        j0,j1=int(loaded_ticks[0]),int(loaded_ticks[-1])
        wrist_info['contact_window']=follow(kin,f,j0,j1)
        block=slice(j0,j1+1)
        metrics['contact_support']=dict(peak_to_peak_com_mm=np.ptp(com[block],axis=0)*1000,
          minimum_per_foot_N=support[block].min(0),both_feet_above_10N_fraction=np.mean(support[block].min(1)>10.),
          left_load_ratio_span=np.ptp(support[block,0]/np.maximum(support[block].sum(1),1e-8)))
        if idx is not None and idx>=j0:wrist_info['to_center']=follow(kin,f,j0,idx)
    for row in seq:
        s,e=round(row['start_s']/DT),round(row['end_s']/DT)
        row['signed_by_digit_J']=dict(zip(FINGERS,f[s:e+1,8]@workload[s:e+1]))
        row['five_s']=DT*five[s:e+1].sum()
        row['wrist']=follow(kin,f,s,e)
    if center['pair']:
        x=center['at_cross'][0]
        wrist_info['over_center_grasp']=follow(kin,f,round(x['start_s']/DT),round(x['end_s']/DT))
    task=bool(passed and metrics['inside_load_budget'] and metrics['unintended_peak_N']<=1 and max(bad.values(),default=0.)<=1)
    metrics.update(cross_s=center['time_s'],cross_414_s=electrical['time_s'],held_over_center=center['held'],held_over_414=electrical['held'],
        post_center_s=center['post_s'],cross_pair=center['pair'],center=center,electrical=electrical,
        loaded_digits=[s for j,s in enumerate(FINGERS) if total_loaded[j]],all_five_s=DT*five.sum(),max_digits=counts.max(),
        five_with_thumb_pair_s=DT*(five&(mask>0)).sum(),longest_five_s=DT*max((e-a for a,e in spans),default=0),
        digits_at_center=at_center,loads_at_center_N=None if idx is None else grip[idx],
        wrist_follow=wrist_info,thumb_oppose_excursion_deg=np.rad2deg(np.ptp(kin[:,10])) if not baseline else None,
        task=task,strict=bool(task and center['held']))
    if not baseline:metrics['dfq']=dfq_measure(dfq,hand_q,hand_v,motor,u)
    metrics['hand_self_contact']=dict(max_load_N=self_load.max(),duration_s=DT*np.sum(self_load>FMIN),max_depth_mm=1000*self_depth)
    metrics['hand_body_contact']=dict(max_load_N=body_contact.max(),peak_s=DT*body_contact.argmax() if body_contact.any() else None,
        duration_s=DT*np.sum(body_contact>FMIN),impulse_Ns=DT*body_contact.sum(),end_N=body_contact[-1],
        final_second_peak_N=body_contact[-500:].max(),pairs=body_pairs)
    metrics=json.loads(json.dumps(metrics,default=lambda x:x.tolist(),allow_nan=False))
    dump(p/'summary.json',metrics)
    table(p/'contacts.csv','tick time_s digit geom target px py pz nx ny nz Fn_N torque_Nm distance_m local_x local_y local_z local_nx local_ny local_nz face'.split(),contacts)
    table(p/'incidental.csv','tick time_s geom target normal_N distance_m'.split(),other)
    table(p/'hand_body.csv','tick time_s geom body normal_N distance_m'.split(),body_rows)
    table(p/'opposed.csv','digits tick previous_rad current_rad weaker_N dot alignment span_m torque_Nm third_digit_Nm opposing_face'.split(),
          [list(v[:9])+[json.dumps(v[9]),v[10]] for v in evidence])
    np.savez_compressed(p/'trace.npz',signals=f,power=power,finger_N=grip,finger_torque_Nm=workload,finger_names=FINGERS,
        thumb_pair_N=pairload,thumb_mask=mask,wrist=kin,wrist_columns='x y z pad_x pad_y pad_z palm_pitch wrist_roll wrist_pitch wrist_yaw oppose base_x base_y base_z'.split(),
        underside_top_N=faces,columns='door_N lever_N door_rad lever_rad lever_speed allhand_N loaded_count opposed delta_lever_rad any_contact'.split(),
        com=com,support_N=support,self_contact_N=self_load,hand_q=hand_q,hand_v=hand_v,motor_Nm=motor)
    print(name,{k:metrics[k] for k in ('events','lever_peak_N','lever_impulse_Ns','held_over_center','strict','cross_s','cross_pair','post_center_s','max_digits','all_five_s','total_opposed_s','opposed_advance_rad','stable','clear','fall','qpos_max_error','qvel_max_error')},flush=True)
    assert err.max()<1.e-8 and not any_ext and max_tau_error<1.e-8,max_tau_error
    for key in ['contacts2','device2','power2','grip2']:
        if key in z:assert metrics[key+'_max_error'] is not None and metrics[key+'_max_error']<1.e-7,key
    return metrics
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tapes',nargs='*',type=Path)
    parser.add_argument('--skip-baseline',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    logic_tests();dump(OUT/'protocol.json',PROTOCOL)
    if not args.skip_baseline:
        old=audit(BASE,'p214',True)
        assert old['powered_stable'] and old['verified_pinch'] and not old['held_over_center'] and all(old[k+'_max_error']<1e-8 for k in ('contacts2','device2','power2'))
    for t in args.tapes:audit(t,t.stem)
