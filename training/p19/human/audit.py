"""Freeze walk_fit before reading the held-out 08_04 recording. No selection."""
try:from .gait_reference import *
except ImportError:from gait_reference import *

def sha(file):return sha256((HERE/file).read_bytes()).hexdigest()
def circular(x):return (x+.5)%1.-.5
def fundamental(y):
    a=2*np.mean(y*np.cos(TAU*PHASE));b=2*np.mean(y*np.sin(TAU*PHASE))
    return dict(sin=b,cos=a,peak_phase=np.arctan2(b,a)/TAU%1.,amplitude=np.hypot(a,b))
def check():
    files=['walk_fit.npz','walk_fit.json','maneuvers.npz','maneuvers.json']
    hashes={name:sha(name) for name in files}
    meta=json.loads((HERE/'walk_fit.json').read_text())
    maneuvers=json.loads((HERE/'maneuvers.json').read_text())
    assert meta['fit_keys']==list(TRAIN) and meta['cycles']==4
    assert set(r['name'] for r in maneuvers.values())==set(SUPPORT)
    assert '08_04' not in TRAIN+SUPPORT
    with np.load(HERE/'walk_fit.npz',allow_pickle=False) as f:
        data=dict(f)
    keys=list(data['names']);D=design(PHASE)
    assert data['raw_cycles'].shape==(4,GRID,len(keys))
    assert np.isfinite(data['raw_cycles']).all()
    np.testing.assert_allclose(np.column_stack([data[k] for k in keys]),D@data['coeff'],atol=1.e-10)
    for k in ODD:np.testing.assert_allclose(data[k],-np.roll(data[k],GRID//2),atol=1.e-10)
    for k in keys:
        if k.startswith('L_'):np.testing.assert_allclose(data[k],np.roll(data['R_'+k[2:]],GRID//2),atol=1.e-10)
    # Subject 08 processed here only after the fitting files are hashed and validated.
    ref,arr,hold=cycle_fit(('08_04',))
    metrics={}
    for k in keys:
        fit=data[k];test=ref[k]
        a=fit-fit.mean();b=test-test.mean()
        na=norm(a);nb=norm(b)
        metrics[k]=dict(train_fundamental=fundamental(fit),diagnostic_fundamental=fundamental(test),
                        shape_corr=(a@b)/(na*nb) if na*nb>1.e-9 else None,
                        rmse=rms(fit-test),centered_rmse=rms(a-b),
                        train_ptp=float(np.ptp(fit)),diagnostic_ptp=float(np.ptp(test)))
    assert all(hashes[p]==sha(p) for p in files)
    diag=dict(frozen_sha256=hashes,fit=meta['fit_keys'],holdout=list(hold['fit_keys']),
              holdout_medians=hold['cycle_medians'],holdout_clips=hold['clips'],metrics=metrics)
    (HERE/'diagnostics.json').write_text(json.dumps(diag,indent=2,allow_nan=False),encoding='utf8')
    with (HERE/'phase_samples.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        wr=csv.writer(fp)
        wr.writerow(['cycle_fraction']+keys+['root_mid_dy_L_per_cycle'])
        for j in range(GRID):
            wr.writerow([PHASE[j]]+[format(data[k][j],'.9g') for k in keys+['root_mid_dy_L_per_cycle']])
    print('Frozen SHA-256 unchanged. Straight train 4 cycles, holdout 2 cycles.')
    for k in ('root_mid_y_L','hip_mid_y_L','left_anchor_proxy','L_knee_rad','L_foot_pitch_rad','shoulder_hip_yaw_rad'):
        r=metrics[k]
        print(k,'train/diagnostic p2p %.4f %.4f, corr %.3f'%(r['train_ptp'],r['diagnostic_ptp'],r['shape_corr']))
if __name__=='__main__':check()
