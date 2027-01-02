"""Run the sealed P1.10 teacher only on new development seeds. Resume by row."""
from signals111 import *
class Record(Teacher):
    def __init__(self):
        super().__init__()
        self.samples=[]
    def choose(self,e,v,w,cue,age):
        x=sense(self,e,v,w,cue,age)
        super().choose(e,v,w,cue,age)
        self.samples.append(dict(tick=self.clock,age=age,x=x,scores=self.decisions[-1][3],selected=self.selected))
def sample(seed):
    s=spec_at(seed)
    e=environment('flat');m=e.model;d=e.data
    m.opt.gravity[:]=(0.,0.,-9.81);m.geom_friction[e._feet,0]=s['mu']
    e.reset(seed,False)
    cmd,force=plan(s);cues=schedule(s);c=Record()
    view=SimpleNamespace(data=SimpleNamespace(qpos=d.qpos.view(),qvel=d.qvel.view()),dt=DT)
    view.data.qpos.flags.writeable=False;view.data.qvel.flags.writeable=False
    for i in range(1,s['pulses'][0][0]+33):
        ac=c.act(view,*cmd[i-1],int(cues[i-1]))
        d.ctrl[:]=np.clip(e.stand+np.clip(ac,-1.5,1.5),e._lo,e._hi)
        d.xfrc_applied[e._torso,:2]=force[i]
        mj.mj_step(m,d,nstep=10)
        mj.mj_fwdPosition(m,d)
        if d.qpos[2]<.58 or math.hypot(*d.qpos[4:6])>math.sin(.39):break
    return dict(seed=seed,samples=c.samples,n=i,sha=digest(OUT/'final.npz'))
def train_data(n,workers):
    R.mkdir(exist_ok=True,parents=True)
    path=R/'lessons.jsonl'
    historic=[json.loads(x) for x in path.read_text(encoding='utf8').splitlines()] if path.exists() else []
    k=len(historic);seeds=list(range(6101000,6101000+n))
    assert seeds[:k]==[x['seed'] for x in historic]
    total=sum(len(x['samples']) for x in historic)
    start=time.perf_counter()
    with ProcessPoolExecutor(workers) as pool,path.open('a',encoding='utf8') as f:
        for j,row in enumerate(pool.map(sample,seeds[k:]),k+1):
            f.write(encode(row)+'\n');f.flush()
            total+=len(row['samples'])
            if j%24==0 or j==n or j==k+1:print(j,total,'events',round(time.perf_counter()-start,1),'s',flush=True)
if __name__=='__main__':train_data(int(sys.argv[1]),int(sys.argv[2]))
