"""Kinematic audit of the P1.13 level-walking panel and CMU 08_04."""
import os,sys,json
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
OUTDIR=Path(__file__).resolve().parent
sys.path.insert(0,str(OUTDIR.parent))
from policy113 import run13, fingerprint, environment, E13, load, digest, np, VERSIONS
from human.g1_compare import measured_cycles
from human.gait_reference import cycle_fit, PHASE
from concurrent.futures import ProcessPoolExecutor

REF,_,INFO=cycle_fit(('08_04',))
KEYS={'lateral':'root_mid_y_L','ankle_separation':'ankle_gap_x_L','knee':'L_knee_rad','shoulder':'L_shoulder_swing_rad','torso':'shoulder_hip_yaw_rad','support_proxy':'left_anchor_proxy'}

def describe(wave,summary,L):
    y=wave['root_mid_y_L']
    out={k:summary[k] for k in ('net_speed_mps','step_rate_spm','advance_per_step_m','advance_per_step_L')}
    out['leg_m']=L
    out['width_L']=float(np.mean(wave['ankle_width_path_L']))
    out['width_m']=out['width_L']*L
    out['transfer_pp_L']=summary.get('root_mid_y_pp_L',summary.get('peak_to_peak_root_mid_y_L'))
    a=2.*np.mean(y*np.exp(2j*np.pi*PHASE))
    out['lateral_peak_phase']=float((np.angle(a)/(2*np.pi))%1.)
    out['lateral_amplitude_L']=float(abs(a))
    for label,k in KEYS.items():
        out[label+'_corr']=float(np.corrcoef(wave[k],REF[k])[0,1])
    return out

def one(job):
    k,s=job
    r,c=run13(k,s)
    mask=(np.arange(r.n+1)>=s['a']+33)&(r.cmd[:r.n+1,0]>.10)
    f,m=measured_cycles(environment('flat').model,r.q,50.,mask)
    return dict(family=k,seed=s['seed'],hash=fingerprint(r),cycles=m['intervals'],metrics=describe(f,m,m['leg_m']),wave=f['root_mid_y_L'].tolist())

def main():
    specs=[s for g,_,s in load(E13/'specs.json') if g=='walk']
    assert len(specs)==10
    with ProcessPoolExecutor(2) as pool:
        rows=[]
        for row in pool.map(one,[(k,s) for s in specs for k in VERSIONS]):
            rows.append(row)
            if len(rows)%6==0:print('done',len(rows),flush=True)
    if (E13/'episodes.json').exists():ref=load(E13/'episodes.json')
    else:ref=[json.loads(line) for p in ('baseline','previous','new') for line in (E13/(p+'.jsonl')).read_text(encoding='utf8').splitlines() if line.strip()]
    hashes={(r['family'],r['seed']):r['hash'] for r in ref}
    for r in rows:
        assert r['hash']==hashes[r['family'],r['seed']],(r['family'],r['seed'])
    hm=describe(REF,INFO['cycle_medians'],INFO['clips'][0]['leg_m'])
    info={'cmu08_04':dict(metrics=hm,cycles=2,wave=REF['root_mid_y_L'].tolist())}
    for k in VERSIONS:
        selected=[r for r in rows if r['family']==k]
        metrics={j:float(np.median([s['metrics'][j] for s in selected])) for j in hm}
        phases=[s['metrics']['lateral_peak_phase'] for s in selected]
        assert np.ptp(phases)<.5
        info[k]=dict(metrics=metrics,cycles=sum(len(r['cycles']) for r in selected),wave=np.mean([r['wave'] for r in selected],axis=0).tolist())
    for k,v in info.items():print(k,v['cycles'],{a:round(b,5) for a,b in v['metrics'].items()})
    report=dict(clip=INFO['clips'][0],specs_sha256=digest(E13/'specs.json'),verified=len(rows),summary=info,trials=rows)
    (OUTDIR/'gait.json').write_text(json.dumps(report,allow_nan=False,indent=1),encoding='utf8')
    if (OUTDIR/'chart.py').exists():
        from chart import draw
        draw(info)
if __name__=='__main__':main()
