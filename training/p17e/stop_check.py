"""Independent end-to-end check of stop counters against uninterrupted MuJoCo integration."""
from stop_fit import *
from sim17e import rollout as simulate,motion
from stopper import Controller as Stop
import importlib

def builds(seed,count):
    rng=np.random.default_rng(seed)
    for j in range(count):
        n=int(rng.integers(152,253))
        v=rng.uniform(.16,.26)
        w=float(rng.uniform(.16,.32))*[0,1,-1,0][(j//5+j)%4]
        hits=[]
        kind=['quiet','brake','brake','motion','varied'][j%5]
        pieces=[(n,v,w)]
        if kind=='brake':
            hits=[(25+n+int(rng.integers(-7,10)),rng.uniform(3.,8.),rng.uniform(-180.,180.))]
        if kind=='motion':
            hits=[(25+int(rng.integers(30,n-35)),rng.uniform(4.,10.),rng.uniform(-180.,180.))]
        if kind=='varied':
            pieces=[(n//3,.15,0.),(n//3,rng.uniform(.26,.34),w),
                    (int(rng.integers(18,49)),0.,0.),(n//3,.19,-w)]
        yield kind,motion(seed+j,pieces,hits,mu=rng.uniform(.36,.78),stop=int(rng.integers(90,111)))
class Controller:
    def __init__(self,p):
        name,base,feedback=p
        gait=importlib.import_module(name).Controller(base)
        self.ctrl=gait if feedback is None else Stop(feedback,gait)
    def act(self,e,v,w):return self.ctrl.act(e,v,w)
def block(job):
    kind,s,name,base,candidates=job
    values={}
    for label,parameters in candidates:
        r=simulate(s,'stop_check',(name,base,parameters))
        first=min(i for i in range(s['a'],s['n']) if r.cmd[i,0]==0 and r.cmd[i,1]==0)
        if label=='original':
            before=r.q[:first+1].copy()
            prevctrl=r.ctrl[:first+1].copy()
        else:
            assert np.array_equal(before,r.q[:first+1])
            assert np.array_equal(prevctrl,r.ctrl[:first+1])
        tail=r.t[-11:]
        ok=(not r.fall and r.ct[-11:].all() and tail[:,4].max()<=math.radians(5.) and tail[:,8].max()<=.5 and tail[:,10].mean()<=.08)
        err=float(np.linalg.norm(r.t[-1,:2]-r.ref[-1,:2]));yaw=float(abs(r.t[-1,3]-r.ref[-1,2]))
        values[label]=dict(err=err,yaw=yaw,stop=bool(ok),alive=not r.fall,
                   precise=bool(ok and err<=.05 and yaw<=.15),n=r.n,pre_stop=bool(r.n<first))
    return dict(name=name,kind=kind,s=s,results=values)
def agg(rows):
    out={}
    for k in rows[0]['results']:
        vals=[r['results'][k] for r in rows]
        good=[r for r in vals if r['stop']]
        stats={f:sum(r[f] for r in vals) for f in ('alive','precise','stop','n','pre_stop')}
        stats['n_cases']=len(vals)
        stats['stop_median_cm']=float(np.median([r['err'] for r in good])*100.) if good else None
        out[k]=stats
    return out
def check(a):
    tasks=[]
    tools=[('original',None)]
    for tag in a.candidates:
        p=np.load(HOME/tag/'best.npy')
        tools.append((tag,p))
    bases={}
    source=json.loads((HOME/(a.replay+'.json')).read_text()) if a.replay else None
    for base in source['bases'] if source else a.bases:
        if source:
            label=base
            value=np.array(source['bases'][label])
        else:
            label,path=base.split('=',1)
            value=np.load(HERE/path)
        bases[label]=value.tolist()
        if source:
            tasks.extend((r['kind'],r['s'],label,value,tools) for r in source['rows'] if r['name']==label)
        else:
            tasks.extend((kind,s,label,value,tools) for kind,s in builds(a.seed,a.count))
    with ProcessPoolExecutor(max_workers=4) as pool:rows=list(pool.map(block,tasks))
    total={}
    for name in bases:
        by=[r for r in rows if r['name']==name]
        total[name]={k:agg([r for r in by if k=='total' or r['kind']==k]) for k in ('total','quiet','brake','motion','varied')}
        print(name,total[name]['total'])
        print('brake',total[name]['brake'])
    (HOME/(a.output+'.json')).write_text(json.dumps(dict(bases=bases,summary=total,rows=rows),indent=1))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('output')
    a.add_argument('--bases',nargs='+',default=['mixed=../p17/run/mixed/best.npy'])
    a.add_argument('--candidates',nargs='+',default=['stage1'])
    a.add_argument('--count',type=int,default=40)
    a.add_argument('--seed',type=int,default=1252100)
    a.add_argument('--replay',help='Re-use the exact base parameters and starts from a prior panel.')
    check(a.parse_args())
