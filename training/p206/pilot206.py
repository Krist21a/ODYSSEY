from control206 import *
def flatcase(i,d=4.,v=.448):
    return dict(scenario(i,'regular'),dist=d,mode='idle',request=v,right=bool(i%2),flat=True)
def trial(job):
    c,n=job
    r=run206(c,n)
    return {k:r[k] for k in ['seed','success','fall','travel','approach_done','cruise','step_cm','cadence','sample_slip','brake_sway','position_error','elapsed','steps','hash','steps_log']}|dict(case=c,tag=n)
if __name__=='__main__':
    jobs=[(flatcase(i),'P205') for i in [2163100,2163101]]+[(dict(flatcase(i,4.,v),period=p),'imit') for v in [.448,.6,.8] for p in [.46,.49,.51] for i in [2163100,2163101]]
    with ProcessPoolExecutor(7) as ex:
        rows=[]
        for r in ex.map(trial,jobs):
            rows.append(r);put(R6/'pilot.json',rows);print(r['tag'],r['seed'],r['case']['request'],r['case'].get('period'),r['success'],r['fall'],*[round(r[k],3) for k in ['travel','cruise','step_cm','cadence','sample_slip','elapsed']],flush=True)
