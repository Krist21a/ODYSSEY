from transfer import *
def unit(arg):
    p=arg;r=approach_safe(p)
    if r['ticks']<804 or r['touch']:return None
    pref=r['ctrl'];PROFILE['ctrl']=pref;u=build(pref,0)
    z=Trial().walk().play(u,last=1020)
    if z.d.qpos[2]<.76 or z.peak>1. or z.a.peak_d>15:return None
    m=z.m;w=m.body('right_wrist_yaw_link').id;pos=z.d.xpos[w].copy();r1=z.d.xmat[w].reshape(3,3).copy()
    z.d.qpos[:]=Z0;mj.mj_kinematics(m,z.d)
    diff=pos-z.d.xpos[w];ang=np.linalg.norm(r1-z.d.xmat[w].reshape(3,3))
    score=np.linalg.norm(diff)+ang*.13+max(.78-z.a.door,0)*.15
    return dict(score=score,p=p,diff=diff.tolist(),ang=ang,door=z.a.door,cmd=pref)
Z0=np.load(SRC/'reach.npz')['qpos'][1020]
if __name__=='__main__':
    rng=np.random.default_rng(215303)
    rows=sum([json.loads((HERE/'thigh'/(k+'.json')).read_text()) for k in ('scan','refine')],[])
    ps=[r['p'] for r in sorted(rows,key=lambda r:r['key']) if r['ticks']==804 and not r['touch']]
    examples=[]
    for i in range(96):
        p=ps[i%len(ps)].copy();p[1]+=rng.uniform(.025,.085);p[0]+=rng.uniform(-.019,.015);examples.append(p)
    best=1.;hist=[]
    with ProcessPoolExecutor(7) as pool:
        for x in pool.map(unit,examples):
            if not x:continue
            pref=x.pop('cmd');hist.append(x)
            if x['score']<best:
                best=x['score'];np.savez_compressed(RUN/'align.npz',ctrl=pref,args=json.dumps(x['p']));print(x,flush=True)
            (RUN/'align.json').write_text(json.dumps(hist))
