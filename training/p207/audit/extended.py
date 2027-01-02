"""Two new PPO-only 100-episode sets. Use full 2 ms force measurements for the first 16 seeds of each set."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from p207.audit.evaluate import *
from p207.audit.actor import audit as actor_check
from p116.cabinet import build
from functools import lru_cache
from zipfile import BadZipFile
DST=HERE/'extended'
FIRST=(2177100,2178100)
INDEX={s+i:20. if s==FIRST[0] else 4. for s in FIRST for i in range(100)}
SW={**PROTO,'extended':digest(Path(__file__)),'actor':digest(HERE/'actor.py')}

@lru_cache(maxsize=1)
def model():
    m=build(x=500.285,y=-.12)
    check((m.nq,m.nv,m.nu,m.neq)==(38,37,29,0) and m.opt.timestep==.002 and m.jnt_type[0]==0,'G1 model')
    check(np.allclose(m.opt.gravity,[0.,0.,-9.81]),'gravity')
    feet=np.array([np.flatnonzero((m.geom_bodyid==m.body(s+'_ankle_roll_link').id)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE)) for s in ['left','right']])
    check(feet.shape==(2,4),'foot spheres')
    for j in range(m.ngeom):
        if m.geom(j).name.startswith('cab_'):m.geom_contype[j]=m.geom_conaffinity[j]=0
    return m,feet
def light(a,c):
    m,feet=model()
    d=mj.MjData(m)
    m.geom_friction[feet,0]=c['mu']
    mj.mj_resetDataKeyframe(m,d,m.key('stand').id)
    rng=np.random.default_rng(c['seed'])
    mj.mju_quatIntegrate(d.qpos[3:7],rng.uniform(-.008,.008,3),1.)
    d.qpos[7:36]+=rng.uniform(-.004,.004,29)
    d.qvel[3:6]=rng.uniform(-.018,.018,3)
    mj.mj_fwdPosition(m,d)
    d.qpos[2]+=.00004-np.min(d.geom_xpos[feet,2]-m.geom_size[feet,0])
    mj.mj_forward(m,d)
    n=len(a['time']);u=a['ctrl']
    check(u.shape==(n,29) and np.isfinite(u).all() and n>1,'commands')
    check(np.array_equal(u[0],d.ctrl),'initial targets')
    check(np.all(u[1:]>=m.actuator_ctrlrange[:,0]) and np.all(u[1:]<=m.actuator_ctrlrange[:,1]),'control range')
    check(np.allclose(a['time'],.02*np.arange(n),rtol=0.,atol=1e-8),'timestamps')
    floor=m.geom('floor').id
    body=[m.body(side+'_'+joint+'_link').id for joint in ('ankle_roll','wrist_yaw') for side in ('left','right')]
    b={k:np.empty_like(a[k]) for k in ['qpos','qvel','contact','com','feet','actuator_force']}
    b['limbs']=np.empty((n,4))
    hit=np.zeros(m.ngeom,bool)
    for i in range(n):
        if i:
            d.ctrl[:]=u[i]
            mj.mj_step(m,d,nstep=10);mj.mj_fwdPosition(m,d)
        b['qpos'][i]=d.qpos;b['qvel'][i]=d.qvel
        b['feet'][i]=d.geom_xpos[feet];b['com'][i]=d.subtree_com[1]
        b['actuator_force'][i]=d.actuator_force
        b['limbs'][i]=d.xpos[body,0]
        gg=d.contact.geom
        hit[:]=False
        hit[gg[gg[:,0]==floor,1]]=True;hit[gg[gg[:,1]==floor,0]]=True
        b['contact'][i]=hit[feet]
    for key,arr in b.items():
        if key!='limbs':compare(key,a[key],arr)
    check(not d.warning.number.any() and not d.xfrc_applied.any() and not d.qfrc_applied.any(),'force or warning')
    check(abs(d.time-a['time'][-1])<1e-7,'simulated time')
    # Missing force channels remain NaN. Explicitly exclude all such measurements in the exported row.
    b.update(case=c,reported=json.loads(str(a['result'])),ctrl=u,time=a['time'],weight=m.body_subtreemass[1]*c['g'],
        sole_radius=m.geom_size[feet,0],loads_2ms=np.full((n,1,7),np.nan))
    info,_=measures(b)
    for key in ['peak_bw','slip_mm','slip_mm_m']:info[key]=None
    return info

def work(seed):
    path=SRC/f'{seed}_PPO.npz'
    dst=DST/'records'/f'{seed}.json'
    if dst.exists():
        row=json.loads(dst.read_text('utf8'))
        if row['software']==SW and digest(path)==row['row']['sha256'] and digest(T/row['actor']['policy'])==row['actor']['weights']:return row
    a=read(path);c=json.loads(str(a['scenario']))
    check(c['seed']==seed and c['dist']==INDEX[seed] and c['request']==.405 and c['flat'] and c['g']==9.81,'extended scenario')
    actor=actor_check(path,model()[0].actuator_ctrlrange.copy())
    detailed=seed%100<16
    row=measures(replay(a,independent=True))[0] if detailed else light(a,c)
    row.update(tag='PPO',path=path.relative_to(T).as_posix(),sha256=digest(path),measured_500Hz=detailed)
    check(row['fall_any']==row['reported_fall'],'unexpected terminal mismatch')
    result=dict(row=row,actor=actor,software=SW)
    save(dst,result)
    return result
def combine(rows):
    info=sorted([r['row'] for r in rows],key=lambda x:x['seed'])
    stats={str(d):summarize([x for x in info if x['goal']==d]) for d in [4.,20.]}
    summary=dict(software=SW,verified=len(info),absent=sorted(set(INDEX)-{x['seed'] for x in info}),
        contact_seeds=[r['seed'] for r in info if r['measured_500Hz']],summary=stats,
        actor_worst={k:max(r['actor']['max_error'][k] for r in rows) for k in rows[0]['actor']['max_error']},
        controls=sum(r['actor']['ticks'] for r in rows),
        note='No comparator in the extended sets. Unassisted actor and exact actuator replay checked for every row. 500 Hz contact load, peak and slip are restricted to the first 16 seed numbers of each set.')
    save(DST/'summary.json',summary)
    with (DST/'cases.csv').open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(info[0]));w.writeheader();w.writerows(info)
    for k,v in stats.items():print(k,'m:',v['n'],'fall',v['fall_any'].get('count'),'stable',v['end_1s_stable'].get('count'),'common',v['goal_once_and_stable'].get('count'),'final',v['goal_at_end_and_stable'].get('count'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,choices=range(1,9),default=8)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    seeds=[s for s in INDEX if (SRC/f'{s}_PPO.npz').exists()]
    check(seeds and (args.partial or len(seeds)==200),'expected all 200 (or --partial during evaluation)')
    with ProcessPoolExecutor(args.jobs) as pool:
        rows=[]
        for item in pool.map(work,seeds):
            rows.append(item)
            if len(rows)%10==0:print(len(rows),len(seeds),flush=True)
    combine(rows)
