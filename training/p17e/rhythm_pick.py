"""Predefined engineering validation of posture variants, without reading the test split."""
from rhythm_fit import STORE, np, ProcessPoolExecutor, encode, argparse
from measures import summarize
from sim17e import rollout,motion
def check(job):
    p,s=job
    r=rollout(s,'rhythm',p)
    d=summarize(r)
    d['lift_cm']=float(np.max(r.low,axis=0).mean()*100.)
    return d
def cases():
    out=[]
    for i,(v,w,amp,deg) in enumerate([(.17,0.,0.,0.),(.21,.25,0,0),(.24,-.255,0,0),(.285,0.,0.,0.),
              (.325,.18,0,0),(.38,0,0,0),(.2,.21,5.7,90),(.22,0,6.2,180),(.205,-.23,6.5,-60)]):
        out.append(motion(1182001+i,[(159+i*4,v,w)],[(86,amp,deg)] if amp else [],.49+.05*(i%6),25,74))
    out.append(motion(1182100,[(85,.16,0.),(94,.305,.22)],mu=.6,stop=81))
    out.append(motion(1182101,[(113,.215,.23),(58,0,0),(102,.229,-.24)],mu=.64,stop=73))
    out.append(motion(1182102,[(164,.19,.0)],[(194,5.2,45)],mu=.59,stop=99))
    return out
def feeling(z):
    # In addition to stopping, favor smoother, less crouched locomotion.
    quality=0.
    for r in z:
        cost=3.5*(not r['alive'])+1.85*(not r['stopped'])+1.5*(not r['done'])+.8*(not r['precise'])
        cost+=min(r['error_cm'],24.)*.11+min(r['yaw_deg'],30)*.046
        quality-=cost
    for r in z[:5]:
        quality-=.024*max(0,(r['cadence'] or 295.)-163)
        quality-=.18*max(0,(r['support_knee_deg'] or 30.)-17)
        quality-=.036*(r['joint_accel_rms'] or 50.)
        quality-=.42*max(0.,5.-(r['elbow_span_deg'] or 0))
        quality-=.32*max(0.,(r['arm_span_deg'] or 0)-28.)
        quality-=.24*abs(r['lift_cm']-2.8)
    return quality/len(z)
def options(p):
    yield p.copy()
    for shift,T,knee,elbow,arm in [
        (0.,.0,.0,.064,.76),(.0,.010,-.027,.06,.72),(.0,.014,-.052,.056,.68),
        (.012,.025,-.074,.063,.66),(.018,.030,-.095,.071,.64),(.016,.024,-.12,.065,.69),
        (.005,.018,-.08,.079,.67),(.005,.015,-.10,.061,.67),(.0,.0,-.062,.061,.70),
        (.0,.0,-.10,.065,.69),(.02,.0,-.119,.058,.71)]:
        x=p.copy()
        x[0]+=T;x[1]+=knee;x[2]-=.30*knee
        x[3]+=shift;x[13]=arm;x[15]=elbow
        yield x
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',default='v2')
    ap.add_argument('--count',type=int,default=12)
    ap.add_argument('--folder',default='variants')
    ap.add_argument('--freeze',action='store_true')
    a=ap.parse_args()
    dest=STORE/a.folder
    dest.mkdir(exist_ok=False)
    p0=np.load(STORE/a.source/'best.npy')
    candidates=list(options(p0))[:a.count]
    ss=cases()
    records=[]
    (dest/'cases.json').write_text(encode(ss))
    np.save(dest/'options.npy',np.asarray(candidates))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,p in enumerate(candidates):
            rows=list(pool.map(check,[(p,s) for s in ss]))
            metrics={k:np.mean([r[k] for r in rows[:5] if r[k] is not None]) for k in ('cadence','elbow_span_deg','arm_span_deg','support_knee_deg','joint_accel_rms','error_cm','yaw_deg')}
            metrics.update({k:sum(r[k] for r in rows) for k in ('alive','done','precise','n')})
            metrics.update(index=i,quality=feeling(rows))
            records.append(dict(metrics=metrics,rows=rows))
            (dest/('test_%02d.json'%i)).write_text(encode(records[-1]))
            print('candidate',i,'score %.3f'%metrics['quality'],'complete %.0f/12, precise %.0f/12, cadence %.1f knee %.1f elbow %.1f arm %.1f avg %.2f cm yaw %.2f deg'%tuple(metrics[k] for k in ('done','precise','cadence','support_knee_deg','elbow_span_deg','arm_span_deg','error_cm','yaw_deg')),flush=True)
    selected=int(np.argmax([d['metrics']['quality'] for d in records]))
    totals=dict(source=a.source,chosen=selected,episodes=len(ss)*len(candidates),steps=sum(d['metrics']['n'] for d in records))
    (dest/'selection.json').write_text(encode(totals))
    np.save(dest/'best.npy',candidates[selected])
    if a.freeze:
        with (STORE/'best.npy').open('xb') as f:np.save(f,candidates[selected])
    print(totals,flush=True)
if __name__=='__main__':run()
