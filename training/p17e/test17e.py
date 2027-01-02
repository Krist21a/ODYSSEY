"""Paired simulation and deterministic trace audit. Held-out scenarios are never sent to a trainer."""
from sim17e import *
from measures import summarize
from protocol import heldout
import csv,tempfile,argparse,io,zipfile
from concurrent.futures import ProcessPoolExecutor
from policy17e import Controller as Frozen
class Controller(Frozen):
    # Optional observer telemetry is logged separately from the actuator command.
    def __init__(self,p):
        name,self.trace=p
        super().__init__(name)
    def act(self,e,v,w):
        action=super().act(e,v,w)
        self.trace.append((getattr(self.impl,'signal',0.),getattr(self.impl,'gate',0.),getattr(self.impl,'phase_speed',0.)))
        return action
def check_freeze():
    fp=load(RUN/'policies/frozen.json')
    for name,h in fp['hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    return fp['selected']
def file_at(g,s,k):
    return EVAL/'traces'/f"{g}_{s['seed']}_{k}.npz"
def run(job):
    g,s,labels,audit=job
    data=[]
    first=None
    for label in labels:
        path=file_at(g,s,label)
        with tempfile.TemporaryDirectory(prefix='verify_',dir=RUN) as t:
            dest=Path(t)/'fresh.npz' if audit else path
            store=label in ('old','selected')
            history=[]
            r=rollout(s,__name__,(label,history),dest if store else None)
            if store:
                with zipfile.ZipFile(dest,'a') as z:
                    data_field=io.BytesIO()
                    np.save(data_field,np.asarray(label))
                    z.writestr('model.npy',data_field.getvalue())
            row=summarize(r)
            assert r.fall or r.n==s['n']
            assert np.isfinite(r.q).all() and np.isfinite(r.u).all() and np.isfinite(r.ctrl).all()
            if first is not None:
                assert all(np.array_equal(old,new) for old,new in zip(first,(r.q[0],r.u[0],r.cmd,r.ref,r.force)))
            else:first=(r.q[0],r.u[0],r.cmd,r.ref,r.force)
            if audit and store:
                with np.load(path,allow_pickle=False) as z,np.load(dest,allow_pickle=False) as ref:
                    assert set(z.files)==set(ref.files)
                    for k in z.files:assert np.array_equal(z[k],ref[k]),(g,label,s['seed'],k)
                    assert len(z['time'])==r.n+1
                    assert np.array_equal(z['ctrl'],r.ctrl)
                    assert np.array_equal(z['push'],r.force[:r.n+1])
                    m=environment(s['terrain'])
                    idx=z['contact_geom'];idxf=np.isin(idx,m._feet).any(axis=1)&(idx<getattr(m,'floor_count',1)).any(axis=1)
                    assert np.allclose(z['contact_mu'][idxf],s['mu'])
                    for at,amount,az in s['pulses']:
                        if r.n>=at+5:assert np.isclose(np.linalg.norm(z['push'][at+1:at+6].sum(0)*DT),amount)
            ref=r.ref[-1]
            # Check the foot-centre positioning separately from the final pelvis point.
            offset=r.ft[0,:,:2].mean(axis=0)-r.q[0,:2]
            theta=float(ref[2]-r.ref[0,2])
            shifted=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])@offset
            feet_error=np.linalg.norm(r.ft[-1,:,:2].mean(axis=0)-ref[:2]-shifted)
            hist=np.array(history)
            if label=='selected':
                hp=EVAL/'telemetry'/f"{s['seed']}.npy"
                if audit:assert np.array_equal(np.load(hp),hist)
                else:np.save(hp,hist)
            row.update(model=label,group=g,path=path.relative_to(EVAL).as_posix() if store else '',
                foot_centre_error_cm=feet_error*100,gate_peak=hist[:,1].max(),
                gate_fraction=(hist[:,1]>.5).mean(),phase_mean_s=hist[:,2].mean(),mu=s['mu'])
            data.append(row)
    return data
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('part',choices=['simulate','audit'])
    cli.add_argument('--workers',type=int,default=9)
    a=cli.parse_args()
    selected=check_freeze()
    audit=a.part=='audit'
    labels=['old','trim_only','raw','transient','selected']
    if (RUN/'policies/no_observer.npz').exists():labels.append('no_observer')
    plans=list(heldout())
    if not audit:
        EVAL.mkdir(exist_ok=True,parents=True)
        if (EVAL/'episodes.json').exists():raise FileExistsError(EVAL/'episodes.json')
        for f in ('traces','telemetry'):(EVAL/f).mkdir(exist_ok=True)
        save(EVAL/'cases.json',plans)
    else:
        assert load(EVAL/'cases.json')==json.loads(encode(plans))
    tasks=[(g,s,labels,audit) for g,s in plans]
    rows=[];start=time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for i,res in enumerate(pool.map(run,tasks),1):
            rows.extend(res)
            if i%32==0:print(i,len(rows),round(time.time()-start,2),flush=True)
    check_freeze()
    if audit:
        assert load(EVAL/'episodes.json')==json.loads(encode(rows))
        result=dict(scenarios=len(plans),episodes=len(rows),steps=sum(r['n'] for r in rows),
               npz_arrays_equal=sum(bool(r['path']) for r in rows),identical_scores=True,matched_starts=True,
               matched_commands=True,integrated_push_checked=True,friction_checked=True,telemetry_checked=True,
               mujoco=mj.__version__)
        save(EVAL/'audit.json',result);print(result)
    else:
        save(EVAL/'episodes.json',rows)
        with (EVAL/'episodes.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader();writer.writerows(rows)
        for g in dict.fromkeys(r['group'] for r in rows):
            print(g,*[(k,sum(r['precise'] for r in rows if r['model']==k and r['group']==g)) for k in labels])
    print(selected,len(plans),len(rows),round(time.time()-start,1))
if __name__=='__main__':main()
