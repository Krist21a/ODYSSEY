"""Task-level criteria, shared by the independent rerun and the comparison reports."""
from engine import *
from collections import Counter,defaultdict

def evaluate_run(run,spec):
    t,ct,ft,low,hops,sc,fall,cmds=run
    n=len(t)-1
    stable=ct.all(1)&(t[:,4]<=math.radians(5))&(t[:,8]<=.50)
    stop=bool(not fall and np.all(stable[-11:]) and t[-11:,12].mean()<=.08)
    row=dict(seed=spec['seed'],survived=int(not fall),n=n,seconds=round(n*.02,4),x=float(t[-1,0]-t[0,0]),
             y=float(t[-1,1]-t[0,1]),heading=float(t[-1,3]-t[0,3]),stop=int(stop),steps=len(hops),
             peak=float(np.rad2deg(t[:,4].max())),slip_mm=float(t[:,9].sum()*1e3))
    if 'program' not in spec:
        if not sc['push']:return dict(row,success=int(stop),mode='quiet')
        a=sc['push_start'];b=a+sc['push_steps']
        good=np.flatnonzero(np.convolve(stable[b:].astype(int),np.ones(11),'valid')==11) if len(t)>=b+11 else []
        ok=bool(not fall and len(good))
        sec=round(float(good[0]+10)*.02,4) if ok else None
        val=[h for h in hops if a<h['start']<a+29 and h['end']<=a+44]
        dx,dy=np.cos(sc['push_angle']),np.sin(sc['push_angle'])
        assisted=[h for h in val if (dx*h['delta'][0]+dy*h['delta'][1])>=.025]
        return dict(row,success=int(ok),mode='push',recovery_s=sec,onset_s=a*.02,
          impulse=sc['push_impulse'],angle=float(np.rad2deg(sc['push_angle'])),
          direction=('X' if abs(dx)>abs(dy) else 'Y')+('+' if (dx if abs(dx)>abs(dy) else dy)>0 else '-'),
          step=int(bool(assisted)),step_ok=int(bool(assisted) and ok),
          span=float(assisted[0]['span']) if assisted else None,lift=float(assisted[0]['height']) if assisted else None)
    a,b,v,w=spec['program'][0]
    duration=.02*(b-a)
    z=t[min(a,n):]
    world=np.diff(z[:,:2],axis=0)
    angle=(z[1:,3]+z[:-1,3])*.5
    ds=world[:,0]*np.cos(angle)+world[:,1]*np.sin(angle)
    dy=world[:,1]*np.cos(angle)-world[:,0]*np.sin(angle)
    fwd=float(ds.sum());side=float(dy.sum());yaw=float(z[-1,3]-z[0,3])
    goal=v*duration; desired=w*duration
    # For an in-place pivot each foot moves only ~1-2 cm per placement.
    # Check alternating clearances, independently of the 3 cm translational rule.
    lifts=[]
    for j in [0,1]:
        edges=np.diff(np.r_[0,~ct[:,j],0])
        for x,y in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            if a<x<=b and y<len(t) and y-x>=3 and low[x:y,j].max()>=.01:
                lifts.append((int(x),j))
    switches=sum(a1[1]!=a2[1] for a1,a2 in zip(sorted(lifts),sorted(lifts)[1:]))
    both=switches>=3 and (v==0 or len({h['foot'] for h in hops if a<h['start']<=b})==2)
    ok=stop and abs(fwd-goal)<=max(.15,.25*goal) and abs(yaw-desired)<=max(.21,.25*abs(desired)) and abs(side)<=.16 and both
    return dict(row,success=int(ok),mode='walk',v=v,w=w,goal_m=goal,goal_rad=desired,distance=fwd,
               turn=yaw,side=side,v_eff=fwd/duration,w_eff=yaw/duration,err_m=abs(fwd-goal),
               err_rad=abs(yaw-desired),both=int(both),lifts=len(lifts),switches=switches)

def job(item):
    mod,p,tag,case,group,save=item
    run=trial(mod,p,case,save)
    return dict(evaluate_run(run,case),policy=tag,group=group)

def load_param(folder):
    return np.load(HERE/'run'/folder/'best.npy') if folder else None

def diagnose():
    roster=sys.argv[1:] or ['selector','recover']
    jobs=[]
    for key in roster:
        name,_,folder=key.partition(':')
        par=load_param(folder)
        if name in ['cadence','gait','move']:
            for v,w in [(.10,0),(.15,0),(.20,0),(.24,0),(.28,0),(0,.35),(0,-.35),(.18,.35),(.18,-.35),(.21,.48),(.20,-.50)]:
                for j in range(2):
                    jobs.append((name,par,key,walk(557211+j,v,w,310,65,25),str(v)+' '+str(w),''))
        else:
            for ang in [180,150,120,90,60,30,0,-30,-60,-90,-120,-150]:
                for mag in [4.5,6.,8.,10.,12.,14.,15.]:
                    jobs.append((name,par,key,force(458219,mag,ang,184,39),str(ang),''))
    with ProcessPoolExecutor(max_workers=8) as pool:
        ans=list(pool.map(job,jobs))
    grouped=defaultdict(list)
    for row in ans: grouped[(row['policy'],row['group'])].append(row)
    for (key,g),batch in grouped.items():
        if batch[0]['mode']=='walk':
            print(key,g,'ok',sum(x['success'] for x in batch),'alive',sum(x['survived'] for x in batch),
                  'v w drift stop steps slip(mm)', np.round([np.mean([x[k] for x in batch]) for k in ('v_eff','w_eff','side','stop','steps','slip_mm')],3))
        else:
            print(key,g,''.join('S' if r['step_ok'] else 'y' if r['success'] else '-' if r['survived'] else 'F' for r in batch),
                  int(np.mean([x['slip_mm'] for x in batch])))
    for k in roster:
        rows=[x for x in ans if x['policy']==k]
        print(k,len(rows),'success',sum(x['success'] for x in rows),'steps',sum(x.get('step_ok',0) for x in rows))

if __name__=='__main__':diagnose()
