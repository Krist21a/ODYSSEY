"""End-to-end rebuild, isolated directory. Uses the previously frozen P211 train template."""
from pathlib import Path
import time,sys,os,subprocess
if __name__=='__main__':
    here=Path(__file__).resolve().parent
    new=here/('replication_'+time.strftime('%Y%m%d_%H%M%S'))
    new.mkdir(exist_ok=False)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',ODY_212_RUN=str(new),PYTHONUTF8='1')
    for stage in ('pilot212','prefix212','samples212','learn212','trial212','assisted212','evaluate212','stress212','failure212','stats212','verify212'):
        print(stage,new,flush=True)
        with (new/(stage+'.stdout.log')).open('w',encoding='utf-8') as out:
            subprocess.run([sys.executable,'-B','-u',str(here/(stage+'.py'))],cwd=here.parent,env=env,
                stdout=out,stderr=subprocess.STDOUT,check=True)
