"""Separate task-speed probe. 2.16 m commanded route on an unobstructed flat floor, no cabinet.
Continuous 20 ms speed commands reproduce p20/bridge.py's straight-line approach law.
"""
from validation import *
def deck(seed):
    rng=np.random.default_rng(seed)
    distance=0.;parts=[];target=2.16
    while True:
        remain=target-.005-distance
        if remain<=.001: break
        v=min(.385,.139+(.385-.139)*min(1.,max(0.,remain/.33)),remain/.02)
        if not parts or v!=parts[-1][1]:parts.append([1,v,0.])
        else:parts[-1][0]+=1
        distance+=v*.02
    return motion(seed,parts,mu=float(rng.uniform(.46,.76)),start=25,stop=104)
def main(workers=3):
    verify(); lock=load(RUN/'lock.json')
    for k,h in lock.items():
        if k!='specs': assert digest(D/k)==h
    jobs=[(tag,'approach',i,deck(9631500+i)) for i in range(8) for tag in TAGS]
    write(RUN/'approach_specs.json',[j[-1] for j in jobs[::4]])
    with ProcessPoolExecutor(workers) as pool:
        a=list(pool.map(eval1,jobs))
        write(RUN/'approach.json',a)
        for tag in TAGS:
            x=[q for q in a if q['tag']==tag]
            print(tag,len(x),sum(k['n'] for k in x),sum(k['precise'] for k in x),[round(float(np.median([k[key] for k in x])),4) for key in ('speed_mps','step_cm_cycle','spm','error_cm','slip_mm_m','jerk_rad_s3')],flush=True)
if __name__=='__main__':main()
