from common211 import *
class Arm211(Sim):
    def __init__(self,c,src):
        super().__init__(c,src)
        self.log=[];self.u2=[v.copy() for row in self.rows[1:] for v in [row[2]]*10]
        self.u2.insert(0,self.rows[0][2].copy())
        self.J=np.zeros((3,self.m.nv))
        self.M=np.empty((self.m.nv,self.m.nv))
        self.safe_offset=0.
        self.response=[]
    def physics(self,u):
        m,d,a=self.m,self.d,self.mon
        q0=d.qvel[:35].copy()
        d.ctrl[:]=u
        mj.mj_step(m,d);a.step(d);self.note()
        self.u2.append(u.copy())
        # Robot-only residual. All machine rows/columns explicitly excluded.
        mj.mj_fullM(m,self.M,d.qM)
        acc=(d.qvel[:35]-q0)/.002
        tau=self.M[28:35,:35]@acc+(d.qfrc_bias-d.qfrc_passive-d.qfrc_actuator)[28:35]
        e=d.ctrl[22:]-d.qpos[29:36]
        self.log.append(np.r_[tau,e,d.qvel[28:35]])
        self.response.append([d.time,a.fl,a.lever])
        assert not d.warning.number.any() and not d.xfrc_applied.any() and not d.qfrc_applied.any()
    def probe(self,n):
        for i in range(n):
            self.i+=.1;u=self.at(self.i)
            for k in range(10):self.physics(u)
            mj.mj_fwdPosition(self.m,self.d)
            self.save('probe');self.observe()
def reference(src):
    # Precompute a nominal response under the independently calibrated, unlocked fixture.
    with np.load(src) as z:c=json.loads(str(z['scenario']))
    c=dict(c,locked=False,damping=1.,friction=1.,resistance=1.)
    a=Arm211(c,src)
    for _ in range(190):
        a.probe(1)
        if a.mon.peak_l>.1:break
    if a.mon.peak_l<=.1:raise RuntimeError('No nominal contact')
    a.probe(5)
    return np.asarray(a.log)
def calc_ref(c):
    src=tmpl(c['seed']);p=OUT211/'data'/f"nominal_{c['seed']}.npy"
    if not p.exists():np.save(p,reference(src))
    return c['seed'],len(np.load(p))
def capture(c):
    path=OUT211/'data'/('contact_'+fname(c)+'.npz')
    if not path.exists():
        a=Arm211(c,tmpl(c['seed']));a.probe(len(np.load(OUT211/'data'/f"nominal_{c['seed']}.npy"))//10)
        np.savez_compressed(path,history=a.log,truth=a.response,case=json.dumps(c))
    return fname(c)
if __name__=='__main__':
    batch(calc_ref,[c for k in ('train','dev','test') for c in schedule(k) if c['condition']=='normal'],7,'reference')
    batch(capture,list(schedule('train'))+list(schedule('dev')),7,'capture2')
