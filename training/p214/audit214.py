"""Independent 500 Hz control-tape audit for the G1 cabinet. No state playback.
All sources are read-only. Results go to checks/. See checks/protocol.json.
"""
from pathlib import Path
import argparse,csv,json,sys,hashlib,math,itertools
import numpy as np
import mujoco as mj

HERE=Path(__file__).resolve().parent
T=HERE.parent
BASE=T.parent/'films'/'AfterTwelveYears_II'/'take.npz'
OUT=HERE/'checks'
sys.path.insert(0,str(T))
DT=.002
FMIN=.065
FINGERS=("thumb","index","middle","ring","little")
PROTOCOL=dict(
    sampling='One measured contact set per 2 ms step, before any post-step forward kinematics. Thresholds fixed for both tapes.',
    units='m, rad, s, N, N s and J. Times since dynamics reset.',
    loaded_digit_N=FMIN,max_normal_dot=-.8,min_contact_span_m=.003,min_axial_alignment=.65,
    pinch_min_contiguous_samples=25,pinch_min_net_progress_rad=.010,
    pinch='Distinct digits simultaneously loaded on the lever control. Require opposing normals and normals pointing toward one another along the contact chord. Strong evidence additionally requires >=50 ms uninterrupted on one pair, net advance >=0.010 rad and positive mechanical work by those digits in that interval. Report thumb pair separately. Multiple contacts on one side do not qualify.',
    separate_assist='Report a distinct third digit doing positive forward work while an opposing pair is held. A net-driving pair and an assisting finger may coexist. Strong assisted motion uses the same 50 ms and .01 rad thresholds.',
    faces='Contact point and inward normal additionally expressed in the target geom frame. An opposed-face tag checks opposite outer sides on the same principal axis separately from the main chord test.',
    work='Sum of measured contact wrenches from the loaded pair projected on the physical hinge, integrated against measured forward angular displacement. Excludes palm, other digits and gravity. Positive work is necessary here but not proof of force closure.',
    aggregate_face='Second, controller-compatible metric. Sum thumb contacts against the underside and other finger contacts on top of the original pad with |z|>0.037 m, |nz|>0.80. Require both sums >0.065 N. Pooled load may include changes of partner, and does not suffice for the strict pinch test.',
    release='All cabinet-to-hand contacts absent for final 1 s and wrist origins >=55 mm behind cabinet origin. Report minimum final geometric separation separately.',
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
def fixed(c):
    from p116.cabinet import build
    m=build(x=c['dist']+.285,y=c['side']-.12,resistance=c['resistance'],locked=c['locked'],gravity=c['g'])
    feet=np.array([np.flatnonzero((m.geom_bodyid==m.body(s+'_ankle_roll_link').id)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE)) for s in ('left','right')])
    m.geom_friction[feet,0]=c['mu']
    d=mj.MjData(m);mj.mj_resetDataKeyframe(m,d,m.key('stand').id)
    if c.get('jitter',True):
        r=np.random.default_rng(c['seed'])
        mj.mju_quatIntegrate(d.qpos[3:7],r.uniform(-.008,.008,3),1.)
        d.qpos[7:36]+=r.uniform(-.004,.004,29)
        d.qvel[3:6]=r.uniform(-.018,.018,3)
    mj.mj_fwdPosition(m,d)
    d.qpos[2]+=.00004-np.min(d.geom_xpos[feet,2]-m.geom_size[feet,0])
    mj.mj_forward(m,d)
    if not c['locked']:
        m.dof_damping[-1]=.020*c['damping']
        m.dof_frictionloss[-1]=.006*c['friction']
        mj.mj_forward(m,d)
    return m,d

def dex(c):
    from hand214 import world
    m,d,*_=world(case=c)
    return m,d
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

def audit(src,name,baseline=False):
    p=OUT/name;p.mkdir(exist_ok=True,parents=True)
    z=dict(np.load(src))
    c=json.loads(str(z['scenario'])) if 'scenario' in z else json.loads(str(np.load(BASE)['scenario']))
    m,d=(fixed if baseline else dex)(c)
    assert m.opt.timestep==DT and m.jnt_type[0]==mj.mjtJoint.mjJNT_FREE and not m.neq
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
    for k in range(n):
        prev=float(d.qpos[lq]);fd=fl=total=0.;fs=[False,False];forces={};torque={};seen=[];touch=False
        if k:
            d.ctrl[:]=u[k];mj.mj_step(m,d)
        any_ext=any_ext or bool(d.xfrc_applied.any() or d.qfrc_applied.any())
        if d.warning.number.any() or abs(d.time-k*DT)>1e-8:raise RuntimeError(('Integrator',k,d.time,d.warning.number))
        q=d.qpos;v=d.qvel
        for j,ct in enumerate(d.contact):
            g1,g2=ct.geom
            if floor in (g1,g2):
                h=fgeom[g2 if g1==floor else g1]
                if h>=0:fs[h]=True
                continue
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
    clear=bool(not f[-500:,9].any() and stand[:,3].min()>.055 and finalgap>0.)
    passed=bool('power_s' in interlock.events and stable and not fall and clear)
    misc=f[:,5]-f[:,0]-f[:,1]
    aux={s:float(max(v[4] for v in other if v[3]==s)) for s in sorted(set(v[3] for v in other))}
    if not baseline:
        joint=[m.joint(f'dex_{s}_{j}').qposadr[0] for s in FINGERS for j in (0,1)]
        excursion=np.rad2deg(np.ptp(z['qpos'][:,joint],axis=0)).reshape(5,2)
    else:excursion=np.zeros((5,2))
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
        min_base_m=min_z,max_tilt_rad=max_tilt,final_wrist_margin_m=stand[:,3].min(),final_min_gap_m=finalgap,
        final_bilateral_fraction=stand[:,1].mean(),final_max_base_speed=stand[:,2].max(),final_max_tilt_rad=stand[:,0].max(),
        fall=fall,stable=stable,clear=clear,powered_stable=passed,inside_load_budget=bool(f[:,1].max()<=20 and DT*f[:,1].sum()<=2.5))
    for key,data in [('contacts2',f[:,:2]),('device2',f[:,2:4]),('power2',power),('grip2',grip)]:
        if key in z:metrics[key+'_max_error']=float(np.max(abs(data.astype(float)-z[key]))) if z[key].shape==data.shape else None
    dump(p/'summary.json',metrics)
    table(p/'contacts.csv','tick time_s digit geom target px py pz nx ny nz Fn_N torque_Nm distance_m local_x local_y local_z local_nx local_ny local_nz face'.split(),contacts)
    table(p/'incidental.csv','tick time_s geom target normal_N distance_m'.split(),other)
    table(p/'opposed.csv','digits tick previous_rad current_rad weaker_N dot alignment span_m torque_Nm third_digit_Nm opposing_face'.split(),
          [list(v[:9])+[json.dumps(v[9]),v[10]] for v in evidence])
    np.savez_compressed(p/'trace.npz',signals=f,power=power,finger_N=grip,finger_torque_Nm=workload,finger_names=FINGERS,thumb_pair_N=pairload,underside_top_N=faces,columns='door_N lever_N door_rad lever_rad lever_speed allhand_N loaded_count opposed delta_lever_rad any_contact'.split())
    print(name,{k:metrics[k] for k in ('events','lever_peak_N','lever_impulse_Ns','verified_pinch','total_opposed_s','opposed_advance_rad','stable','clear','fall','qpos_max_error','qvel_max_error')},flush=True)
    assert err.max()<1.e-8 and not any_ext and max_tau_error<1.e-8,max_tau_error
    for key in ['contacts2','device2','power2','grip2']:
        if key in z:assert metrics[key+'_max_error'] is not None and metrics[key+'_max_error']<1.e-7,key
    return metrics
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tapes',nargs='*',type=Path)
    parser.add_argument('--skip-fixed',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    logic_tests();dump(OUT/'protocol.json',PROTOCOL)
    if not args.skip_fixed:
        old=audit(BASE,'fixed',True)
        assert old['powered_stable'] and not old['verified_pinch'] and all(old[k+'_max_error']<1e-8 for k in ('contacts2','device2','power2'))
    for t in args.tapes:audit(t,t.stem)
