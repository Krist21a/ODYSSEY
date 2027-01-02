from precision import *
if __name__=='__main__':
    jobs=[(r,f,g,dp,10,9) for r,f in [(48,6),(53,7),(55,8)] for g in (1.,1.125) for dp in (.0045,.007,.009)]
    with ProcessPoolExecutor(4) as pool:
        rows=[]
        for r in pool.map(run,jobs):
            rows.append(r);print(r['jobs'],r['safe_success'],*[round(r[k] or 0,3) for k in ['arm_rad_s','wrist_m_s','acc_rms','doorpeak','peak','max_angle','power_t','tilt']],flush=True)
    save(F/'refine.json',rows)
