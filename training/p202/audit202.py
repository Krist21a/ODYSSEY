"""Reintegrate from reset and motor commands, cross-check the head ray, report paired estimates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from suite202 import *
G=U
import csv
def auditjob(j):
    row,c=j
    path=G/'traces'/row['trace']
    assert sha(path)==row['sha']
    auditrow=audit(path)
    with np.load(path) as z:
        assert json.loads(str(z['scenario']))==c
        m,d,mon,feet,x,y=load_world(c)
        sense=Sight(m)
        q=z['qpos'];n=len(q)
        eyes=[]
        for p in q[:-1]:
            d.qpos[:]=p
            mj.mj_fwdPosition(m,d);eyes.append(sense.observe(d))
        eyes=np.array(eyes)
        if 'signals' in z:np.testing.assert_array_equal(eyes,z['signals'][:,:3])
        t=z['time'];cmd=z['commands']
        look=(q[:-1,0]>c['dist']-.95)&(q[:-1,0]<c['dist']-.20)
        k=round(row['operation_start']*50)
        assert abs(math.hypot(q[k,0]-c['dist'],q[k,1]-c['side'])-row['position_error'])<1.e-10
        assert row['arrival']==(row['position_error']<.06 and abs(yaw(q[k]))<.18 and tilt(q[k])<.15 and np.linalg.norm(z['qvel'][k,:2])<.10)
        assert row['success']==(row['arrival'] and auditrow['power'] and auditrow['cleared'] and auditrow['stable'] and row['done'] and row['duration']-row['end_sec']>=1.)
        # Measure COM relative to support at each foot exchange, and lateral velocity reversals.
        ct=z['contact'].any(2);ft=z['feet'].mean(2)
        com=z['com'];gap=com[:,1]-ft[:,:,1].mean(axis=1)
        run=(t>1.)&(t<row['approach_done']-.75)
        ss=(ct.sum(1)==1)&run
        sign=ct[:,0].astype(int)-ct[:,1].astype(int)
        offset=gap[ss]*sign[ss]
        pre=(t>row['approach_done']-1)&(t<row['approach_done']+1.2)
        sway=np.ptp(com[pre,1])*100
        v=np.gradient(com[:,1],.02)
        from measures201 import filt
        acc=np.gradient(filt(v[:,None],7).ravel(),.02)
        loadshift=np.mean(offset>0)
        x=dict(inward_fraction=float(loadshift),stance_offset_cm=100*np.mean(offset),sway_cm=sway,
        bearing_deg=np.degrees(np.abs(eyes[look,1])).mean(),view_fraction=eyes[look,0].mean(),
        yaw_waist=np.degrees(q[:-1,19][look]).mean(),pitch_waist=np.degrees(q[:-1,21][look]).mean(),
        speed_mid=float((q[run,0][-1]-q[run,0][0])/np.ptp(t[run])),late_short=sum(abs(v)<.09 and t0>row['approach_done']-1.0 for t0,v,side in row['steps_log']),
        lateral_peak=float(np.max(abs(acc[pre]))),p99_ms=float(np.percentile(z['loop_ms'][25:],99)),overruns=int((z['loop_ms'][25:]>20).sum()))
    return auditrow,x
def summarize():
    protocol=dict(jobs=[]);rows=[]
    for version in ('P20_P201','P202'):
        protocol['jobs']+=read(G/(version+'_protocol.json'))['jobs']
        rows+=read(G/(version+'.json'))
    assert len(rows)==58
    for seed in range(2084100,2084116):
        records=[np.load(G/'traces'/f'{seed}_{tag}.npz') for tag in ('P20','P201','P202')]
        for a in records:
            for k in ('qpos','qvel'):np.testing.assert_array_equal(a[k][0],records[0][k][0])
            assert str(a['scenario'])==str(records[0]['scenario'])
        for a in records:a.close()
    rec=[];table=[]
    for r in rows:
        with np.load(G/"traces"/r["trace"]) as a:enrich(a,r)
    with ProcessPoolExecutor(4) as pool:
        for i,(au,m) in enumerate(pool.map(auditjob,[(r,c) for r,(c,n) in zip(rows,protocol['jobs'],strict=True)])):
            rec.append(au);r=rows[i];assert r['tag']==protocol['jobs'][i][1]
            table.append({k:v for k,v in {**r,**m}.items() if not isinstance(v,(list,dict))})
            if i%20==19:print(i,flush=True)
    video=audit(Q/'movie.npz')
    put(G/'replay.json',dict(rows=rec,verified=len(rec),substeps=sum(r['substeps'] for r in rec),film=video))
    with (G/'trials.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in table for k in r)));w.writeheader();w.writerows(table)
    keys='extra post recoil count step_cm cadence speed_mid short late_short overlap onset lead idle lat_cm lat_acc lateral_peak inward_fraction stance_offset_cm sway_cm jerk arm_jerk bearing_deg view_fraction yaw_waist pitch_waist slip_mm position_error door_peak_N lever_peak_N duration p99_ms'.split()
    result={}
    for g,tag in sorted({(r['group'],r['tag']) for r in rows}):
        group=[r for r in table if r['group']==g and r['tag']==tag]
        result[g+'_'+tag]=dict(n=len(group),**{k:sum(r[k] for r in group) for k in ('arrival','success','power','fall','cleared','false_on','overruns')},**{k:float(np.median([r[k] for r in group])) for k in keys})
    put(G/'summary.json',result)
    pairs={}
    for tag in ('P20','P201'):
        a,b=[[r for r in table if r['group']=='regular' and r['tag']==n] for n in ('P202',tag)]
        assert len(a)==len(b)==16 and all(x['seed']==y['seed'] for x,y in zip(a,b))
        idx=np.random.default_rng(201203).integers(0,16,(10000,16))
        def delta(k):
            d=np.array([x[k]-y[k] for x,y in zip(a,b)])
            return dict(mean=float(d.mean()),lo=float(np.percentile(d[idx].mean(1),2.5)),hi=float(np.percentile(d[idx].mean(1),97.5)))
        pairs[tag]={k:delta(k) for k in keys}
    put(G/'paired.json',pairs)
    for k in ('regular_P20','regular_P201','regular_P202'):print(k,result[k])
if __name__=='__main__':summarize()
