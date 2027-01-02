"""Change the nominal standoff BEFORE the run. Never change any body after reset."""
from join import *
def job(item):
    path,dx,dy=item
    key=path.stem
    with np.load(path) as a:c=json.loads(str(a['scenario']))
    c['dist']-=dx;c['side']+=dy
    c.update(approach_dx=dx,approach_dy=-dy)
    pref=path.with_name(key+'_walk.npz')
    name=key+'_'+str(round(dx*1000))+'_'+str(round(dy*1000))
    out=F/'docking'/(name+'.npz')
    try:
        r=work.episode13(c,out,prefix=pref)
        with np.load(out) as z:
            r['door_peak']=z['contacts2'][:,0].max()
            r['before']=z['contacts2'][:round(r['handoff']*500)].max()
            r['miss']=np.linalg.norm(z['qpos'][round(r['handoff']*50),:2]-[c['dist'],c['side']])
            r['key']=name
            r['ok']=bool(r['safe_success'] and r['before']==0. and r['door_peak']<20 and r['miss']<.06)
        return r
    except Exception as e:return dict(key=name,error=repr(e),ok=False)
if __name__=='__main__':
    (F/'docking').mkdir(exist_ok=True)
    jobs=[]
    for dx in [.033,.041,.025,.049,.055]:
        for opt in read('attempts.json'):
            if 'result' not in opt or opt['result']['fall'] or opt['dist']==5.45:continue
            p=F/'attempts'/(opt['key']+'.npz')
            jobs.append((p,dx,-.022 if opt['seed']%2 else .022))
    with ProcessPoolExecutor(8) as ex:
        out=[]
        for row in ex.map(job,jobs):
            out.append(row);save(F/'dock.json',out)
            if row['ok']:print(row['key'],row['power_t'],round(row['peak'],3),round(row['door_peak'],2),row['miss'],flush=True)
