from fit215 import *
from thigh215 import approach_safe
SRC=HERE/'run'
def build(prefix,alpha=1.):
    old=np.load(SRC/'targets.npy')
    u=old.copy();i=np.arange(len(u))
    delta=prefix[-1]-np.load(HERE/'prefix.npz')['ctrl'][-1]
    u[:,:22]+=delta[:22]*((1-alpha)*blend(865,804,i)+alpha)[:,None]
    u[:,22:]+=delta[22:]*blend(835,804,i)[:,None]
    fade=blend(804,815,i)*blend(834,816,i)
    u[:,23]-=.092*fade;u[:,28]-=.09*fade
    u[:,23]-=.099*blend(1218,1263,i);u[:,28]-=.148*blend(1218,1263,i)
    return u
def test(arg):
    k,p=arg
    r=approach_safe(p)
    if r['ticks']<804:return []
    pref=r['ctrl'];PROFILE['ctrl']=pref
    a=Trial().walk();rows=[]
    for alpha in [1.,0.,.5]:
        u=build(pref,alpha);z=a.clone().play(u,last=1000)
        d=z.d;w=d.body('right_wrist_yaw_link').xpos-z.origin
        rows.append([k,alpha,z.a.door,z.a.peak_d,z.peak,z.a.peak_l,d.qpos[2],np.linalg.norm(w-[-.18,-.06,.94]),p])
    return rows
if __name__=='__main__':
    rows=[]
    for k in ('scan','refine'):
        rows+=json.loads((HERE/'thigh'/(k+'.json')).read_text())
    ps=[r['p'] for r in sorted(rows,key=lambda r:r['key']) if r['ticks']==804 and not r['touch']][:18]
    with ProcessPoolExecutor(7) as pool:
        out=[]
        for row in pool.map(test,enumerate(ps)):
            out.extend(row)
            (RUN/'select.json').write_text(json.dumps(out))
    print([x[:8] for x in out if x[2]>.8 and x[4]==0 and x[6]>.76][:10])
