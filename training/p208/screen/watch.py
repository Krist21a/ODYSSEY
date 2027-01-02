"""Overlap deterministic audit with evaluation. A trial enters only when writer has closed its NPZ."""
from physics import *
from zipfile import ZipFile, BadZipFile
from concurrent.futures import wait,FIRST_COMPLETED
def ready(p):
    if not p.exists():return False
    try:
        with ZipFile(p) as z:return 'result.npy' in z.namelist()
    except (BadZipFile,PermissionError):return False
def watch(start,n,tag,workers,seconds):
    todo={src(i,tag) for i in range(start,start+n)}
    STATS.mkdir(exist_ok=True)
    submitted=set()
    jobs={}
    now=last=time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        while todo or jobs:
            for p in sorted(todo):
                if len(jobs)>=workers*2:break
                if ready(p):
                    jobs[pool.submit(process,p)]=p
                    todo.remove(p)
            if jobs:
                for job in wait(jobs,timeout=2,return_when=FIRST_COMPLETED).done:
                    p=jobs.pop(job);r=job.result();last=time.perf_counter()
                    submitted.add(p)
                    if len(submitted)%5==0 or len(submitted)==1:
                        print(f'{len(submitted)}/{n}',round(last-now,1),p.name,flush=True)
            elif todo:
                if time.perf_counter()-last>seconds:raise TimeoutError(str(sorted(todo)[:3]))
                time.sleep(2)
    assert len(submitted)==n
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('start',type=int)
    p.add_argument('n',type=int)
    p.add_argument('--tag',default='New')
    p.add_argument('--jobs',type=int,default=3,choices=[1,2,3])
    p.add_argument('--timeout',type=int,default=600)
    args=p.parse_args();watch(args.start,args.n,args.tag,args.jobs,args.timeout)
