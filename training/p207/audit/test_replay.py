"""Regression test against archived P206 successful and fallen 4 m trials. No writes to old directories."""
from evaluate import *
def main():
    examples=[T/f'p206/run/flat/{seed}_P206.npz' for seed in (2165100,2165108)]
    results=[]
    for expected,path in zip((False,True),examples):
        src=read(path);r=json.loads(str(src['result']))
        b=replay(src)
        row,aux=measures(b);results.append(row)
        assert row['fall_any']==expected==r['fall']
        assert row['end_1s_stable']==r['stable']
        for k,j in (('cadence_spm','cadence'),('step_cm','step_cm'),('travel_m','travel')):
            assert abs(row[k]-r[j])<1e-8,(k,row[k],r[j])
        assert aux['grf'].shape==(len(b['time']),2) and row['peak_bw']>1.
    n=10
    short={k:v[:n].copy() if v.ndim and len(v)==len(src['time']) else v for k,v in src.items()}
    replay(short)
    rejected=[]
    for key,j in (('qpos',(6,0)),('qvel',(2,0)),('ctrl',(1,3)),('time',2)):
        fake=dict(short);fake[key]=short[key].copy();fake[key][j]+=.002
        try:replay(fake)
        except ValueError:rejected.append(key)
        else:raise AssertionError('missed '+key)
    print('Success and fall cases reproduced. Rejected changes:',rejected)
if __name__=='__main__':main()
