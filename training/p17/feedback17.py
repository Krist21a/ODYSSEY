"""Exploratory paired counterfactual, independent of search and the frozen test score."""
import tempfile
from scores import *
from mixed import Controller as Closed

class Controller:
    """Compute nominal targets once, then replay the raw commands in a pushed world."""
    def __init__(self,job):
        self.mode,self.tape=job
        self.ref=Closed(params('mixed'))
        self.i=0
    def act(self,e,v,w):
        if self.mode=='record':
            a=self.ref.act(e,v,w)
            self.tape.append(a.copy())
            return a
        a=self.tape[self.i]
        self.i+=1
        return a

def landing(z,t,which=1):
    # First stable contact transition following the start of the push, at 50 Hz.
    f=z['contact']
    for i in range(t+1,min(len(f)-1,t+36+(which-1)*35)):
        js=np.flatnonzero((~f[i-2:i].any(axis=0)) & f[i:i+2].all(axis=0))
        if len(js)>1:return None
        if len(js):
            which-=1
            if which:continue
            j=int(js[0])
            foot=z['feet'][i,j,:2]
            return j,i,foot,foot-z['qpos'][i,:2]
    return None

def measure(job):
    s,r=job
    start,imp,deg=s['pulses'][0]
    unit=np.array([math.cos(math.radians(deg)),math.sin(math.radians(deg))])
    tape=[]
    with tempfile.TemporaryDirectory(dir=RUN,prefix='qa_') as work:
        nom=Path(work)/'no_force.npz'
        op=Path(work)/'feedforward.npz'
        quiet=dict(s,pulses=[])
        ref=rollout(quiet,__name__,('record',tape),nom)
        assert len(tape)==s['n']
        baseline=rollout(s,__name__,('replay',tape),op)
        with np.load(OUT/r['path']) as full,np.load(nom) as control,np.load(op) as feed:
            for k in ('qpos','qvel','contact','ctrl'):
                assert np.array_equal(full[k][:start+1],control[k][:start+1])
                assert np.array_equal(full[k][:start+1],feed[k][:start+1])
            assert np.array_equal(full['ctrl'][start+1],control['ctrl'][start+1])
            assert np.array_equal(feed['ctrl'],control['ctrl'][:len(feed['ctrl'])])
            n=min(len(full['push']),len(feed['push']))
            assert np.array_equal(feed['push'][:n],full['push'][:n])
            dctrl=abs(full['ctrl'][:start+26]-control['ctrl'][:len(full['ctrl'][:start+26])])
            a,b=landing(full,start),landing(control,start)
            data=dict(seed=r['seed'],pulse_Ns=imp,closed_pass=r['success'],closed_alive=r['survival'],
                      quiet_pass=stats(ref,quiet)['success'],open_pass=stats(baseline,s)['success'],
                      open_alive=int(not baseline[4]),open_steps=len(baseline[0])-1,
                      peak_control_change_rad=float(dctrl.max()),paired=bool(a and b and a[0]==b[0]))
            if data['paired']:
                data.update(foot=['left','right'][a[0]],time_pushed=(a[1]-start)*DT,time_clean=(b[1]-start)*DT,
                            foot_shift_m=float(np.linalg.norm(a[2]-b[2])),along_force_m=float((a[2]-b[2])@unit),
                            pelvis_relative_shift_m=float(np.linalg.norm(a[3]-b[3])))
            series=[]
            for number in (1,2,3):
                a,b=landing(full,start,number),landing(control,start,number)
                row=dict(seed=r['seed'],number=number,paired=bool(a and b and a[0]==b[0]))
                if row['paired']:
                    row.update(foot=['left','right'][a[0]],time_s=round((a[1]-start)*DT,3),
                               time_clean_s=round((b[1]-start)*DT,3),
                               shift_m=float(np.linalg.norm(a[2]-b[2])),
                               proj_m=float((a[2]-b[2])@unit),
                               relative_proj_m=float((a[3]-b[3])@unit))
                series.append(row)
            return data,series

def check():
    rows=json.loads((OUT/'episodes.json').read_text(encoding='utf8'))
    specs={s['seed']:s for g,s,pol in json.loads((OUT/'motion_cases.json').read_text()) if g=='one'}
    tasks=[(specs[r['seed']],r) for r in rows if r['group']=='one' and r['policy']=='mixed']
    assert len(tasks)==len(specs)==64
    with ProcessPoolExecutor(max_workers=6) as pool:
        results=list(pool.map(measure,tasks))
    data=[d for d,_ in results]
    all_steps=[r for _,seq in results for r in seq]
    summary=[]
    for number in (1,2,3):
        valid=[r for r in all_steps if r['paired'] and r['number']==number]
        summary.append(dict(number=number,n=len(valid),positive=sum(r['proj_m']>0 for r in valid),
                            **{'median_'+k:float(np.median([r[k] for r in valid]))
                               for k in ('time_s','shift_m','proj_m','relative_proj_m')}))
    print(summary)
    print([s for s in all_steps if s['seed']==782036])
    (OUT/'footfalls17.json').write_text(encode(dict(summary=summary,rows=all_steps)),encoding='utf8')
    valid=[d for d in data if d['paired']]
    result={k:sum(d[k] for d in data) for k in ('paired','closed_pass','closed_alive','quiet_pass','open_pass','open_alive')}
    result.update(n=len(data),pre_push_equal=True,open_targets_equal=True,
                  changed=sum(d['peak_control_change_rad']>1e-6 for d in data),
                  positive_projection=sum(d['along_force_m']>0 for d in valid))
    for k in ('foot_shift_m','along_force_m','pelvis_relative_shift_m'):
        result['median_'+k]=float(np.median([d[k] for d in valid])) if valid else None
    file=OUT/'feedback17.json'
    doc=encode(dict(summary=result,rows=data))
    if file.exists():assert file.read_text(encoding='utf8')==doc
    else:file.write_text(doc,encoding='utf8')
    print(result)
    print(next(r for r in data if r['seed']==782036))
if __name__=='__main__':check()
