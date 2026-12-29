"""Free-base MuJoCo policy rollouts, shared by training and blind evaluation."""
import os, sys, json, importlib, math, hashlib, time
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from g1_env import G1Env
from evaluate import Recorder, recovery, encode
from ppo import load_policy

@lru_cache(maxsize=4)
def environment(n,gravity):
    return G1Env(gravity=gravity,horizon=n)

@lru_cache(maxsize=2)
def baseline(name):
    return load_policy(HERE.parent/'runs'/'trial'/name)

def yaw(q):
    a,b,c,d=q[3:7]
    return math.atan2(2.*(a*d+b*c),1.-2.*(c*c+d*d))

def landings(feet,low,contact):
    result=[]
    for side in (0,1):
        air=~contact[:,side]
        edges=np.diff(np.r_[0,air,0])
        for start,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            if start==0 or end>=len(air): continue
            delta=feet[end,side,:2]-feet[start-1,side,:2]
            high=float(low[start:end,side].max())
            span=math.hypot(*delta)
            if end-start>=3 and high>=.01 and span>=.03:
                result.append(dict(foot=int(side),start=int(start),end=int(end),
                    height=high,span=span,delta=delta.tolist()))
    return sorted(result,key=lambda x:x['start'])

def trial(name,params,spec,save='',debug=False):
    seed=spec['seed']
    n=spec.get('horizon',200)
    push=spec.get('push',False)
    e=environment(n,spec.get('g',9.81))
    obs=e.reset(seed,push)
    m,d=e.model,e.data
    if 'amp' in spec:
        sc=e.scenario
        ang=spec['angle']
        f=spec['amp']/.10
        sc.update(push_impulse=spec['amp'],push_angle=ang,force_xy=[f*math.cos(ang),f*math.sin(ang)],
                  push_start=spec.get('at',sc['push_start']))
        e._make_schedule()
    sc=e.scenario.copy()
    ph=spec.get('program',[])
    cmds=np.zeros((n+1,2))
    for a,b,v,w in ph:cmds[a:b]=[v,w]
    legacy=name in ('fixed','latest','initial')
    e.max_offset=.07 if legacy else 1.5
    if not legacy:
        pi=importlib.import_module(name).Controller(params)
    elif name!='fixed':
        actor=baseline(name)
    ft,ct,low=(np.empty((n+1,2,3)), np.empty((n+1,2),bool),np.empty((n+1,2)))
    track=np.empty((n+1,13))
    if save:
        rec=Recorder(m);rec.begin()
        digest=hashlib.sha256(d.qpos.tobytes()+d.qvel.tobytes()+cmds.tobytes()+encode(sc).encode()).hexdigest()
    def record(i,tilt,slip):
        sph=d.geom_xpos[e._feet]
        ft[i]=sph.mean(axis=1)
        ft[i,:,2]-=.005
        ct[i]=e._touch.any(axis=1)
        low[i]=sph[:,:,2].min(axis=1)-.005
        q,u=d.qpos,d.qvel
        track[i]=(q[0],q[1],q[2],yaw(q),tilt,u[0],u[1],u[5],math.hypot(*u[3:6]),slip,
                  d.subtree_com[1,0],d.subtree_com[1,1],math.hypot(*u[:2]))
    record(0,math.acos(max(-1,min(1,-float(obs[63])))),0)
    if save:rec.record(d,np.zeros(29),False,0.,0.)
    for i in range(n):
        if not legacy:
            act=pi.act(e,*cmds[i])/e.max_offset
        else:
            act=np.zeros(29) if name=='fixed' else np.asarray(actor(obs),dtype=np.float32)
        obs,reward,fall,timeout,info=e.step(act)
        record(i+1,info['tilt'],info['slip'])
        if save:rec.record(d,act,info['pushed'],info['slip'],reward)
        if fall or timeout:break
    N=i+1
    ft,ct,low,track=ft[:N+1],ct[:N+1],low[:N+1],track[:N+1]
    track[:,3]=np.unwrap(track[:,3])
    hops=landings(ft,low,ct)
    if save:
        t=rec.finish()
        assert np.array_equal(ct,t['contact'])
        t.update(terminated=fall,truncated=timeout,reason=info['reason'],seed=seed,gravity=e.gravity,
                 policy=name,scenario=encode(sc),program=encode(ph),control_dt=e.dt,initial_sha256=digest,
                 feet=ft,sole_clearance=low,push=np.vstack((np.zeros((1,2)),e._schedule[:N])),
                 cmd=cmds[:N+1],events=encode(hops))
        np.savez_compressed(save,**t)
    if debug:
        print(str(seed),N,sc['push_start'],'angle',np.round(sc['push_angle'],2),'impulse',round(sc['push_impulse'],1),hops)
        for t in range(max(0,sc['push_start']-2) if push else 0,N+1,3 if push else 10):
            print('%3d'%t, np.round(track[t,:8],3),np.round(ft[t,:,:2].ravel(),3),ct[t].astype(int),np.round(low[t],3))
    return track,ct,ft,low,hops,sc,fall,cmds[:N+1]

def force(seed,amp,deg,n=115,at=24):
    return dict(seed=seed,push=True,amp=amp,angle=float(np.deg2rad(deg)),horizon=n,at=at)

def walk(seed,v,w,n=180,stop=0,start=17):
    return dict(seed=seed,horizon=n,program=[[start,n-stop,v,w]])

def step_score(run,spec):
    t,ct,ft,low,hops,sc,fall,cmds=run
    n=spec.get('horizon',200)
    begin=sc['push_start']
    z=t[begin+5:]
    if len(z)<3:return -15
    end=z[-15:]
    k=len(t)-1
    stable=(ct[begin+5:].all(1)&(z[:,4]<.08726646)&(z[:,8]<.5))
    upright=np.exp(-45*z[:,4]**2-1.6*z[:,12]**2-.05*z[:,8]**2)
    quality=np.exp(-95*end[:,4]**2-12*end[:,12]**2-.14*end[:,8]**2)
    step=[x for x in hops if x['start']>begin and x['end']<=begin+40]
    slip=z[:,9].sum()
    score=(4*(k-begin)/(n-begin) + 2*upright.sum()/(n-begin) + 2*stable.sum()/(n-begin)
           + 3*quality.mean() + (0 if fall else 1.6) - min(1.8,slip*24)
           - 2*z[:,4].mean() - .45*np.minimum(z[:,8],6).mean())
    if spec.get('push'):
        score+= (1.3 if step else .35*min(1,max(0,float(low[begin:].max()))/.024))
        if step: score+=.6*min(1,max(x['span'] for x in step)/.15)
        score-=.25*max(0,len(hops)-2)
    return float(score)

if __name__=='__main__':
    for amp in [5.,10.,14.]:
        s=force(410111,amp,180)
        r=trial('brace',None,s,debug=(amp==10.))
        print(amp,len(r[0]),r[4],step_score(r,s))
