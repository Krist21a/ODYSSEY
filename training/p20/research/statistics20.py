"""Descriptive, seed-paired summary of the frozen held-out evaluation. No policy invocation."""
from pathlib import Path
import numpy as np
import json,csv,hashlib
H=Path(__file__).resolve().parent
E=H.parent/'run/eval'
def js(p):return json.loads(p.read_text(encoding='utf8'))
def save(name,d):
    (H/name).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def main():
    rows=js(E/'results.json')
    rep=js(H/'replays.json'); assert rep['source']==hashlib.sha256((E/'results.json').read_bytes()).hexdigest()
    tests=[r for r in rows if r['group']=='test']
    seeds=sorted({r['seed'] for r in tests})
    policies=['legacy','base','learned']
    assert len(seeds)==16 and len(tests)==48
    cases={case['seed']:case for suite in js(E.parent/'cases.json').values() for case in suite}
    idx={(r['seed'],r['policy']):r for r in tests}
    table={}
    details=[]
    for r,record in zip(rows,rep['recordings'],strict=True):
        assert record['source_sha256']==r['sha256'] and record['trace_sha256']==r['hash'] and record['verified']
        case=cases[r['seed']]
        a={k:r[k] for k in ('seed','policy','group','mode','speed','steps','duration','arrival','opened','touched','power','cleared','stable','success','fall','false_on','door_peak_N','lever_peak_N','max_depth_mm','arm_work','slip_mm','contact_impulse_Ns','position_error','approach_done','operation_start','door_contact','door_open','lever_contact','power_on','end_sec','tilt_max_deg','end_double_support','filename','sha256','hash')}
        a.update({k:case[k] for k in ('dist','side','mu','g','resistance','locked')})
        a.update({k+'_valid_s':record['events_s'].get(k) for k in ('door_contact','lever_contact')})
        a.update(dock_dx_m=r['err'][0],dock_dy_m=r['err'][1],dock_yaw_rad=r['err'][2])
        details.append(a)
    with (H/'trials.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
    # One independent resampling unit is one physical condition, not one tick.
    seed=2016047;draw=np.random.default_rng(seed).integers(0,len(seeds),size=(20000,len(seeds)))
    for key in ('duration','power_on','door_peak_N','lever_peak_N','position_error','slip_mm','arm_work','contact_impulse_Ns','max_depth_mm','tilt_max_deg'):
        v=np.array([[idx[(s,k)][key] for k in policies] for s in seeds])
        tab=dict(conditions=seeds,metrics={})
        for i,k in enumerate(policies):
            z=v[:,i];tab['metrics'][k]=dict(min=float(z.min()),median=float(np.median(z)),mean=float(np.mean(z)),max=float(z.max()))
        for i,j in ((1,0),(2,1),(2,0)):
            delta=v[:,i]-v[:,j]
            tab[f"{policies[i]}_minus_{policies[j]}"]=dict(mean=float(delta.mean()),median=float(np.median(delta)),
                mean_bootstrap_95=np.quantile(delta[draw].mean(1),[.025,.975]).tolist(),min=float(delta.min()),max=float(delta.max()),
                lower=int(sum(delta<0)),same=int(sum(delta==0)),higher=int(sum(delta>0)))
        table[key]=tab
        print(key,'median',np.median(v,axis=0).round(5),{k:(np.round(v,5) if k=='mean_bootstrap_95' else round(v,5)) for k,v in tab['learned_minus_base'].items()})
    save('paired.json',dict(seed=seed,draws=len(draw),n=len(seeds),paired=table))
if __name__=='__main__':main()
