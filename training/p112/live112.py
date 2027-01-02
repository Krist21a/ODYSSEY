"""P1.12 local MuJoCo demo and high-resolution single-process timing. Simulation only."""
from select112 import *
from checkspeed111 import describe
from time import perf_counter_ns,sleep
from contextlib import nullcontext
import argparse,queue
TICK_NS=20000000
def resolve(seed):
    s=next((s for g,k,s in load(E12/'specs.json') if s['seed']==seed),None)
    if s:return s
    for group in ('range','support'):
        src=STORE/group/'specs.json'
        if src.exists():
            for _,s in load(src):
                if s['seed']==seed:return s
    raise ValueError('Unknown scenario seed')
def play(s,name='p112',viewer=False,manual=False,pace=True,rehearse=False,verify=True):
    if manual and not (viewer or rehearse):raise ValueError('Manual control requires --viewer')
    # Pose and friction come from the testbed; only observed state and current
    # user commands plus optional upcoming gesture are passed to the controller.
    with ground(s) as g:
        m,d=g.model,g.data
        g.gravity=s['g'];m.opt.gravity[:]=(0.,0.,-s['g']);m.geom_friction[g._feet,0]=s['mu']
        g.reset(s['seed'],False)
        if name=='range':
            from terrain.range_step import Ranging
            c=Ranging(new_policy('p112'),m,d)
        elif name=='ankle':
            from support_eval112 import Feet,SUP,CANDIDATES,space
            # Allocate the FK model before the clock starts, even if the first push is late.
            space()
            c=Feet(CANDIDATES[load(SUP/'lock.json')['selected']])
        else:c=new_policy(name)
        q=d.qpos.view();u=d.qvel.view();q.flags.writeable=False;u.flags.writeable=False
        state=SimpleNamespace(data=SimpleNamespace(qpos=q,qvel=u),dt=DT)
        v=w=0.;k=0;duration=0;force=(0.,0.)
        nominal();arena()
        commands,forces=plan(s);cues=schedule(s)
        outbox=queue.SimpleQueue()
        keys={26:'W',43:'3',91:'D',121:'J',184:'1',211:'A',255:'4',290:'W',327:'0',356:'S'}
        if viewer:
            from mujoco import viewer as ui
            win=ui.launch_passive(m,d,key_callback=outbox.put,show_left_ui=False,show_right_ui=False)
        else:win=nullcontext()
        act=[];choice=[];cycle=[];lag=[];miss=[];fell=False
        qpos=[q.copy()];qvel=[u.copy()];ctrl=[d.ctrl.copy()]
        with win as vw:
            if vw is not None:
                vw.cam.azimuth=139.;vw.cam.elevation=-12.;vw.cam.distance=2.9
                vw.cam.lookat[:]=[0,0,.72];vw.sync()
            i=0;start=perf_counter_ns()
            while (i<470 if rehearse else (manual or i<s['n'])) and (vw is None or vw.is_running()):
                target=start+i*TICK_NS
                if pace:
                    left=target-perf_counter_ns()
                    if left>550000:sleep((left-500000)*1e-9)
                    while perf_counter_ns()<target:pass
                tick=perf_counter_ns()
                count=len(c.decisions)
                if manual or rehearse:
                    if rehearse and i in keys:outbox.put(ord(keys[i]))
                    while not outbox.empty():
                        code=outbox.get()
                        key=chr(code).upper() if 0<=code<128 else ''
                        if key=='W':v=.218;w=0.
                        elif key in (' ','S'):v=w=0.
                        elif key=='A':v=.20;w=.21
                        elif key=='D':v=.20;w=-.21
                        elif key and key in '01234567':k=int(key)
                        elif key and key in 'IJKL':
                            force={'I':(45.,0.),'K':(-45.,0.),'J':(0.,45.),'L':(0.,-45.)}[key]
                            duration=5
                    if duration:duration-=1
                    else:force=(0.,0.)
                else:
                    v,w=commands[i];k=int(cues[i]);force=forces[i+1]
                    if getattr(c,'preview_ok',False):c.notice(announcement(cues,i))
                begin=perf_counter_ns()
                ac=c.act(state,v,w,k)
                wall=(perf_counter_ns()-begin)*1.e-6
                if len(c.decisions)>count:choice.append(wall)
                act.append(wall)
                d.ctrl[:]=np.clip(g.stand+np.clip(ac,-1.5,1.5),g._lo,g._hi)
                d.xfrc_applied[g._torso,:2]=force
                mj.mj_step(m,d,nstep=10);mj.mj_fwdPosition(m,d)
                if not manual:
                    qpos.append(q.copy());qvel.append(u.copy());ctrl.append(d.ctrl.copy())
                if vw is not None:
                    momentum=np.linalg.norm(centroid(q,u))
                    terrain=getattr(c,'ground',None)
                    grad=math.degrees(math.atan(terrain.gradient[0])) if terrain else 0.
                    mode=('MANUAL' if manual or rehearse else 'PRESET')
                    gesture=['Walk','Signal R','Signal L','Reach R','Reach L','Spread','Look','Gather'][k]
                    text1=f'ASTERIA  /  {name.upper()}     {mode}     {i*DT:.2f}s\n{v:.2f} m/s   {w:+.2f} rad/s    {gesture}\n|H|  {momentum:.2f} kg m^2/s    slope est. {grad:+.1f} deg\nAct  {wall:.2f} ms   /  20 ms    Late cycles {len(miss)}'
                    if force[0] or force[1]:text1+='\nExternal push'
                    text2='W  walk     A D  turn     S  stop     0 - 7  gesture\nI J K L  push     Esc  exit' if manual or rehearse else 'Scripted trial   /   Esc  exit'
                    with vw.lock():vw.cam.lookat[:]=[q[0],q[1],q[2]-.06]
                    vw.set_texts([(None,mj.mjtGridPos.mjGRID_TOPLEFT,text1,''),(None,mj.mjtGridPos.mjGRID_BOTTOMLEFT,text2,'')])
                    vw.sync()
                end=perf_counter_ns()
                if pace:
                    lag.append((tick-target)*1.e-6)
                    if end>target+TICK_NS:miss.append(i)
                cycle.append((end-tick)*1.e-6)
                i+=1
                if q[2]<.58 or math.hypot(*q[4:6])>math.sin(.39):
                    fell=True;break
        seconds=(perf_counter_ns()-start)*1.e-9
        same=None
        if verify and not (manual or rehearse or viewer):
            h=hashlib.sha256(b''.join(np.asarray(vv).tobytes() for vv in (qpos,qvel,ctrl))).hexdigest()
            src=E12/('episodes.json' if name in FAMS else 'variants.json')
            family=name
            if name=='range' or 8418000<=s['seed']<8418200:src=STORE/'range/episodes.json'
            if name=='ankle' or 8714000<=s['seed']<8718100:
                src=STORE/'support/episodes.json'
                family={'ankle':load(STORE/'support/lock.json')['selected'],'p112':'reference'}.get(name,name)
            entry=next((x for x in load(src) if x['family']==family and x['seed']==s['seed']),None)
            if entry is not None:
                same=h==entry['hash']
                assert same,(h,entry['hash'],s['seed'],name)
        return dict(seed=s['seed'],family=name,steps=i,pace=pace,manual=manual,viewer=viewer,fall=fell,verified=same,
                    elapsed=seconds,deadline_misses=miss,act=act,cycle=cycle,choice=choice,lag=lag)
def summarize_runs(rows):
    return dict(trials=len(rows),steps=sum(r['steps'] for r in rows),falls=sum(int(r['fall']) for r in rows),
        late=sum(len(r['deadline_misses']) for r in rows) if rows[0]['pace'] else None,
        verified=sum(r['verified']==True for r in rows),
        **{col:describe([v for r in rows for v in r[col]]) for col in ('act','cycle','choice','lag')})
def benchmark():
    seal()
    # Cold import/model construction and the optional viewer are deliberately excluded.
    warm=motion(7888900,[(110,.202,.15)],[[69,4.8,86.]],.59,25,82)
    for name in FAMS:play(warm,name,pace=False,verify=False)
    both=(8212000,8212001,8212002,8212003,8212004,8212005,8222000,8232000)
    data={name:[play(resolve(i),name,pace=False) for i in both] for name in FAMS}
    data['terrain']=[play(resolve(i),pace=False) for i in (8252000,8252001,8252009,8262000,8263000)]
    data['paced']=[play(resolve(i)) for i in (8222000,8232000,8252000,8262000)]
    info={k:summarize_runs(v) for k,v in data.items()}
    save(STORE/'speed.json',dict(overview=info,raw=data))
    for k,d in info.items():print(k,d['steps'],d['choice'],d['cycle'],d['late'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=8212001)
    p.add_argument('--policy',choices=['p112','p111','p110','causal','no_h','no_ground','no_blend','range','ankle'],default='p112')
    for key in ('unpaced','viewer','manual','rehearse','benchmark'):p.add_argument('--'+key,action='store_true')
    a=p.parse_args()
    if a.benchmark:benchmark()
    else:
        r=play(resolve(a.seed),a.policy,a.viewer,a.manual,not a.unpaced,a.rehearse)
        print(encode(summarize_runs([r])))
        if a.viewer and a.rehearse:save(STORE/'viewer.json',r)
