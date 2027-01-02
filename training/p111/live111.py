"""P1.11 wall-clock G1 simulation. Viewer is optional. Never connects to hardware.
Headless mode runs a locked scenario. Keyboard commands only work with --viewer.
"""
from core111 import *
from release111 import Controller,FixedArms
from adaptive111 import Adaptive,AD
from checkspeed111 import describe
import argparse,queue
from time import perf_counter_ns,sleep
from contextlib import nullcontext
def overlay(i,v,w,k,c,ms,over,force,free):
    label=['Walk','Signal R','Signal L','Reach R','Reach L','Spread','Lean','Gather'][k]
    mode=c.menu[c.selected][0] if 0<c.tracker.age<67 else 'nominal'
    hud=f'P1.11   /   G1     {i*DT:6.2f} s\n{v:.3f} m/s      {w:+.2f} rad/s\n{k}   {label}      |   {mode}\nAct   {ms:.2f} ms   /   20 ms\nLate cycles   {over}'
    fx,fy=force
    if fx or fy:hud+=f'\nPush   {fx:+.0f}  {fy:+.0f} N'
    tip='W  forward    A / D  steer    S  stop\n0 - 7  gesture    I J K L  push    Esc  exit' if free else 'Preset   /   Esc  exit'
    return [(None,mj.mjtGridPos.mjGRID_TOPLEFT,hud,''),(None,mj.mjtGridPos.mjGRID_BOTTOMLEFT,tip,'')]
def demo(seed,viewer=False,free=False,pace=True,rehearse=False,impulse=4.5,send='J',tick=121,arms='full'):
    if not 0.<=impulse<=10.:raise ValueError('Pulse must be 0 to 10 Ns')
    if free and not viewer and not rehearse:raise ValueError('Manual mode needs --viewer')
    if rehearse:
        free=True
        events={26:'W',43:'3',91:'D',tick:send,184:'1',211:'A',255:'4',290:'W',327:'0',356:'S'}
    s=next((s for g,c,s in load(DEST/'specs.json') if s['seed']==seed),None)
    registry=DEST
    if s is None and (R/'sequence/specs.json').exists():
        registry=R/'sequence'
        s=next((s for s in load(registry/'specs.json') if s['seed']==seed),None)
    if s is None and (AD/'specs.json').exists():
        registry=AD
        s=next((s for label,s in load(registry/'specs.json') if s['seed']==seed),None)
    if not s:raise ValueError('Unknown seed in the three evaluation panels')
    g=environment('flat');m=g.model;d=g.data
    m.opt.gravity[:]=(0.,0.,-9.81);m.geom_friction[g._feet,0]=s['mu']
    g.reset(s['seed'],False)
    state=SimpleNamespace(data=SimpleNamespace(qpos=d.qpos.view(),qvel=d.qvel.view()),dt=DT)
    state.data.qpos.flags.writeable=False;state.data.qvel.flags.writeable=False
    factory={'full':Controller,'adaptive':Adaptive,'off':FixedArms}[arms]
    c=factory();cmd,push=plan(s);cue=schedule(s)
    # Warm caches. Simulated qpos/qvel and gesture clocks are left untouched.
    nominal()
    q=queue.SimpleQueue()
    if viewer:
        from mujoco import viewer as ui
        win=ui.launch_passive(m,d,key_callback=q.put,show_left_ui=False,show_right_ui=False)
    else:win=nullcontext()
    v=w=0.;k=0;count=0;loadxy=(0.,0.)
    latency=[];over=0;fell=False;states=[];rates=[];targets=[]
    with win as vw:
        if vw is not None:
            vw.cam.azimuth=139.;vw.cam.elevation=-12.;vw.cam.distance=2.82
            vw.cam.lookat[:]=[0,0,.72];vw.sync()
        print('G1 / local simulation',seed,'manual' if free else 'preset','period 20 ms','arms',arms,flush=True)
        i=0;start=perf_counter_ns()
        while (i<470 if rehearse else (free or i<s['n'])) and (vw is None or vw.is_running()):
            deadline=start+i*20000000
            if pace:
                left=deadline-perf_counter_ns()
                if left>550000:sleep((left-500000)*1e-9)
                while perf_counter_ns()<deadline:pass
            if free:
                if rehearse and i in events:q.put(ord(events[i]))
                while not q.empty():
                    code=q.get()
                    key=chr(code).upper() if 0<=code<128 else ''
                    if key=='W':v=.218;w=0.
                    elif key=='S' or key==' ':v=w=0.
                    elif key=='A':v=.20;w=.21
                    elif key=='D':v=.20;w=-.21
                    elif key and key in '01234567':k=int(key)
                    elif key and key in 'IJKL':
                        f=impulse/(5*DT)
                        loadxy={'I':(f,0.),'K':(-f,0.),'J':(0.,f),'L':(0.,-f)}[key]
                        count=5
                force=loadxy if count else (0.,0.);count=max(0,count-1)
            else:
                v,w=cmd[i];k=int(cue[i]);force=push[i+1]
            begin=perf_counter_ns()
            act=c.act(state,v,w,k)
            latency.append((perf_counter_ns()-begin)*1.e-6)
            d.ctrl[:]=np.clip(g.stand+np.clip(act,-1.5,1.5),g._lo,g._hi)
            d.xfrc_applied[g._torso,:2]=force
            mj.mj_step(m,d,nstep=10);mj.mj_fwdPosition(m,d)
            if vw is not None or rehearse:
                hud=overlay(i+1,v,w,k,c,latency[-1],over,force,free)
                hud[0]=(None,hud[0][1],hud[0][2].replace('G1     ','G1   '+arms+'   '),'')
                if vw is not None:
                    with vw.lock():vw.cam.lookat[:2]=d.qpos[:2]
                    vw.set_texts(hud);vw.sync()
            if not free:
                states.append(d.qpos.copy());rates.append(d.qvel.copy());targets.append(d.ctrl.copy())
            if pace and perf_counter_ns()>deadline+20000000:over+=1
            i+=1
            if d.qpos[2]<.58 or math.hypot(*d.qpos[4:6])>math.sin(.39):
                fell=True;break
    elapsed=(perf_counter_ns()-start)*1.e-9
    verified=None
    if not free and not viewer:
        name={'full':'full' if registry==AD else 'p111','adaptive':'adaptive','off':'no_arms'}[arms]
        source='variants.json' if registry==DEST and arms=='off' else 'episodes.json'
        row=next((r for r in load(registry/source) if r['family']==name and r['seed']==seed),None)
        g.reset(seed,False)
        def full(first,tail):return np.vstack((first,np.asarray(tail))).tobytes()
        sha=hashlib.sha256(full(d.qpos,states)+full(d.qvel,rates)+full(d.ctrl,targets)).hexdigest()
        ref= row['hash'] if row else fingerprint(rollout(s,factory))
        verified=(sha==ref)
        assert verified,(sha,ref)
    result=dict(seed=seed,steps=i,seconds=elapsed,fall=fell,verified=verified,arms=arms,
        act_ms=describe(latency),deadline_misses=over if pace else None,
        selections=[(a,c.menu[j][0]) for a,b,j,z in c.decisions],final_xy=d.qpos[:2].tolist() if free else None)
    if rehearse:
        result['keys']=events;result['impulse_ns']=impulse
        result['end_speed']=float(np.linalg.norm(d.qvel[:2]))
    print(encode(result))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=5812209)
    p.add_argument('--viewer',action='store_true')
    p.add_argument('--manual',action='store_true')
    p.add_argument('--arms',choices=('full','adaptive','off'),default='full',help='Added arm reaction')
    p.add_argument('--impulse',type=float,default=4.5,help='Keyboard impulse in N s (0..10)')
    p.add_argument('--rehearse',action='store_true',help='Feed a 9.4 s script through the keyboard queue')
    p.add_argument('--unpaced',action='store_true')
    a=p.parse_args()
    demo(a.seed,a.viewer,a.manual,not a.unpaced,a.rehearse,a.impulse,arms=a.arms)
