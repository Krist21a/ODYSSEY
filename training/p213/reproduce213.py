"""Fresh standalone run. A resumed output path is never selected automatically."""
import os,sys,time,subprocess
from pathlib import Path
p=Path(__file__).resolve().parent
if __name__=='__main__':
    out=p/('repeat_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir()
    env=dict(os.environ,ODY_213_RUN=str(out),PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    steps=['init213.py','prepare213.py','learn213.py','trainrecords.py','refit213.py','baseline213.py 2','run213.py test','extra213.py','verify213.py','counter213.py','stats213.py','movie213.py','failfilm213.py']
    for step in steps:
        print(out,step,flush=True)
        subprocess.run([sys.executable,'-B','-u',*step.split()],cwd=p,env=env,check=True)
