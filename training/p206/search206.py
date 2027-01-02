from pilot206 import *
if __name__=='__main__':
    jobs=[(dict(scenario(i,'regular'),shift=sh,time_bias=tb),'imit') for sh,tb in [(0,0),(-.2,0),(-.4,0),(-.52,0),(-.30,.075),(-.37,-.06),(-.14,.07)] for i in range(2163102,2163106)]
    with ProcessPoolExecutor(4) as ex:
        rows=[]
        for r in ex.map(trial,jobs):
            rows.append(r);put(R6/'clock.json',rows)
            print(r['case']['shift'],r['success'],*[round(r[k],3) for k in ['cruise','step_cm','cadence','sample_slip','brake_sway']],flush=True)
