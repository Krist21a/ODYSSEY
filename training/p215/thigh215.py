"""Walking prefixes: closed-loop frozen Balance and hand–leg clearance."""
from approach import *
import concurrent.futures as cf
OUT=HERE/'thigh';OUT.mkdir(exist_ok=True)
def score(m,d,a,cmds):
    err=d.qpos[:36]-Z['qpos'][804,:36]
    key=float(np.linalg.norm(err[:2])+np.linalg.norm(err[3:7])*.85+np.linalg.norm(err[7:])*.13+np.linalg.norm(cmds[-1][:29]-Z['ctrl'][804])*.24+a.peak)
    return key,err[:7].round(5).tolist(),np.linalg.norm(err[7:]),np.linalg.norm(cmds[-1][:29]-Z['ctrl'][804]),a.peak
class Touch:
    def __init__(self,m):
        self.m=m;self.ids={i for i in range(m.ngeom) if m.geom(i).name.startswith('dex_') or m.geom(i).name=='right_palm'}
        self.touched={};self.force=np.empty(6)
    def step(self,d,i):
        for j,(a,b) in enumerate(d.contact.geom):
            if b in self.ids:a,b=b,a
            if a not in self.ids:continue
            key=self.m.geom(a).name+':'+self.m.body(self.m.geom_bodyid[b]).name
            mj.mj_contactForce(self.m,d,j,self.force)
            item=self.touched.setdefault(key,[i,i,0,0.]);item[1]=i;item[2]+=1;item[3]=max(item[3],float(self.force[0]))
def repeat(cmds):
    m,d,a,*_=world();t=Touch(m)
    for i,cmd in enumerate(cmds[1:]):
        d.ctrl[:]=cmd
        for j in range(10):
            mj.mj_step(m,d);a.step(d);t.step(d,i)
        mj.mj_fwdPosition(m,d)
    return score(m,d,a,cmds),t.touched

def approach_safe(p):
    dist,side,flex,lean,swing,speed,yaw,roll,mirror,fade,thumb=p[:11]
    endroll=p[11] if len(p)>11 else .046
    m,d,mon,feet,x,y=world()
    c=walk.case(SCENE['seed'],speed,dist);c['side']+=side
    net=walk.brain('Balance')
    st=walk.BrakeState({**c,'brake_mode':int(net.w['mode'])})
    cmds=[d.ctrl.copy()];t=Touch(m)
    for i in range(804):
        obs=st.sense(d.qpos[:36],d.qvel[:35],d.ctrl[:29],i)
        da,dr=walk.motor(st,obs,i,d.qpos[:36],net.w['synergy'])
        mu,k=net.predict(net.features(obs));st.tick(i,k+dr)
        cmd=walk.ST+(mu+da)*walk.SC
        if st.r:cmd=walk.mirror(cmd)
        w=min(1.,(i+1)/20.);f=min(1.,max(0,(i-700)/95))
        cmd[22]+=swing*w*(1-f);cmd[23]+=lean*w*(1-f)-endroll*w*f
        cmd[16]-=mirror*w*(lean*(1-f)-endroll*f)
        cmd[26]+=roll*w*(1-f)
        cmd[28]+=yaw*w*(1-f)-fade*w*f
        d.ctrl[:29]=np.clip(cmd,*m.actuator_ctrlrange[:29].T)
        end=min(1.,max(0.,(i-630)/150))
        v=flex*(1-end)+.25*end
        d.ctrl[29:]=np.minimum((i+1)*np.array([.008,.0035,.008,.008,.008,.008]),np.array([thumb*(1-end)+1.29*end,.08,v,v,v,v]))
        cmds.append(d.ctrl.copy())
        for j in range(10):
            mj.mj_step(m,d);mon.step(d);t.step(d,i)
        mj.mj_fwdPosition(m,d)
        if d.qpos[2]<.56 or t.touched:break
    k,err,qe,ce,peak=score(m,d,mon,cmds)
    return dict(key=k,p=p,error=err,qerr=qe,cerr=ce,peak=peak,touch=t.touched,ticks=len(cmds)-1,stop=st.stop,ctrl=np.asarray(cmds),q=d.qpos.copy(),v=d.qvel.copy())
def bank(n=48):
    return np.random.default_rng(21566).uniform([5.125,-.018,.14,-.042,-.062,.391,-.31,.0,-.3,.06,.4],[5.21,.022,.31,-.005,.008,.426,-.19,.19,.8,.12,1.29],(n,11)).tolist()
def run(ps,tag='scan'):
    rows=[];best=1.e9
    with cf.ProcessPoolExecutor(4) as ex:
        for r in ex.map(approach_safe,ps,chunksize=1):
            ctrl=r.pop('ctrl');q=r.pop('q');v=r.pop('v')
            if r['key']<best and r['ticks']==804 and not r['touch']:
                print(r,flush=True);best=r['key'];np.savez_compressed(OUT/(tag+'.npz'),ctrl=ctrl,args=json.dumps(r['p']),qpos=q,qvel=v)
            rows.append(r)
            (OUT/(tag+'.json')).write_text(json.dumps(rows,indent=1,default=lambda o:o.item()))
def refine():
    ranked=sorted(json.loads((OUT/'scan.json').read_text()),key=lambda r:r['key'])
    rng=np.random.default_rng(21567)
    out=[]
    for k in range(68):
        p=np.array(ranked[[0,1,2,5][k%4]]['p']);p[9]=rng.uniform(.005,.065)
        if k>=8:p+=rng.normal(size=len(p))*[.008,.004,.019,.004,.005,.002,.014,.012,.08,.006,.055]
        out.append(p.tolist()+[rng.uniform(.050,.086)])
    run(out,'refine')

def shape(ctrl,an):
    start,mix,out,turn,head=an
    c=ctrl.copy()
    t=np.arange(len(c));w=np.clip((t-start)/(800-start),0,1)
    w=(w*w*(3-2*w))[:,None]
    c[:,15:29]+=w*(Z['ctrl'][:len(c),15:]-c[:,15:29])
    c[:,23]-=w[:,0]*out
    c[:,28]-=w[:,0]*turn
    c[:,16]+=w[:,0]*head
    c[:,12:15]+=w*mix*(Z['ctrl'][:len(c),12:15]-c[:,12:15])
    return c
def endpoint(tag):
    raw=np.load(OUT/(tag+'.npz'));c=raw['ctrl']
    m,d,a,*_=world();t=Touch(m)
    for i,cmd in enumerate(c[1:751],1):
        d.ctrl[:]=cmd
        for j in range(10):mj.mj_step(m,d);a.step(d);t.step(d,i)
        mj.mj_fwdPosition(m,d)
    assert not t.touched
    trials=[]
    for par in np.random.default_rng(21568).uniform([750,.0,.018,.00,-.015],[782,1.,.080,.099,.053],(96,5)):
        v=shape(c,par)
        e=copy.copy(d);b=copy.copy(a);t=Touch(m)
        for i,cmd in enumerate(v[751:],751):
            e.ctrl[:]=cmd
            for j in range(10):mj.mj_step(m,e);b.step(e);t.step(e,i)
            mj.mj_fwdPosition(m,e)
        r=score(m,e,b,v)
        trials.append(dict(key=r[0],err=r[1],qerr=r[2],cerr=r[3],par=par.tolist(),contact=t.touched,speed=float(np.linalg.norm(e.qvel[:2])),spin=float(np.linalg.norm(e.qvel[3:6]))))
    (OUT/(tag+'_ends.json')).write_text(json.dumps(trials,indent=1))
    eligible=[r for r in trials if not r['contact'] and r['speed']<.025 and r['spin']<.075]
    if not eligible:return
    best=min(eligible,key=lambda r:r['key'])
    u=shape(c,best['par'])
    print(tag,best,repeat(u),flush=True)
    np.savez_compressed(OUT/(tag+'_end.npz'),ctrl=u,args=raw['args'],end=best['par'])
if __name__=='__main__':
    if 'refine' in sys.argv:refine()
    elif 'end' in sys.argv:
        with cf.ProcessPoolExecutor(2) as ex:list(ex.map(endpoint,['scan','refine']))
    else:run(bank())
