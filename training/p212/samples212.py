from prefix212 import *
for _folder in ('data','dev','test','calib','film','models','stress'):(D12/_folder).mkdir(exist_ok=True)
def conditions(part):
    first,n={'train':(2532100,10),'dev':(2532200,4),'test':(2532300,20),'stress':(2532400,5)}[part]
    for j in range(n):
        g=np.random.default_rng(first+j)
        for name,b,f in [('normal',(.7,1.5),(.6,2.)),('tight',(2.,3.5),(4.,7.)),('friction',(1.,2.),(14.,20.)),
                          ('damping',(6.,8.),(1.,3.)),('locked',(.8,1.5),(.6,1.8)),('overload',(20.,27.),(55.,70.)),
                          ('ood',(5.,6.5),(10.,13.5))]:
            if part in ('train','dev') and name=='ood':continue
            seed=first+j
            yield dict(nominal(seed),split=part,condition=name,locked=name=='locked',
                damping=float(g.uniform(*b)),friction=float(g.uniform(*f)))
def key212(c):return str(c['seed'])+'_'+c['condition']
def raw212(d,dv):
    # G1 right arm joint tracking error, velocity, velocity increment, gyro
    return np.concatenate((d.ctrl[22:]-d.qpos[29:36],d.qvel[28:35],d.qvel[28:35]-dv,d.qvel[3:6]))
class Roll212(Session212):
    def __init__(self,c,src=FIXED,driver=prefix203):
        super().__init__(c,src,driver)
        self.raw=[];self.command2=[];self.y=[];self.init_cmd=self.d.ctrl.copy()
        self.updates=[];self.warnings=[]
    def step212(self,u):
        d=self.d;d.ctrl[:]=u;v=d.qvel[28:35].copy()
        mj.mj_step(self.m,d);self.mon.step(d);self.note()
        self.raw.append(raw212(d,v))
        self.command2.append(u.copy())
        self.y.append(self.mon.fl)
    def end(self,label):
        mj.mj_fwdPosition(self.m,self.d)
        self.save(label)
    def sweep(self,rate,n):
        for _ in range(n):
            for j in range(10):
                self.i+=rate*.1
                self.step212(self.at(self.i))
            self.end('probe')
def sample(c):
    p=D12/'data'/(key212(c)+'.npz')
    if not p.exists():
        a=Roll212(c)
        a.sweep(1.,16)
        a.sweep(.14,128)
        a.sweep(.38,12)
        a.sweep(.92,20)
        np.savez_compressed(p,observed=a.raw,force=a.y,condition=json.dumps(c),start=a.start,angles=np.array(a.sub[-len(a.raw):])[:,3])
    return key212(c)
if __name__=='__main__':
    s={k:list(conditions(k)) for k in ('train','dev','test','stress')};put(D12/'protocol.json',s)
    jobs212(sample,s['train']+s['dev'],6,'samples')
