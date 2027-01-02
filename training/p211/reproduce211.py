"""Independent rerun; keep all frozen results intact."""
import os,time,subprocess,sys
from pathlib import Path
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    new=root/('replication_'+time.strftime('%Y%m%d_%H%M%S'))
    new.mkdir(exist_ok=False)
    env=dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',ODY_211_RUN=str(new))
    for item in ['common211','collect211','learn211','trial211','eval211','compare211','failure211','negative211','guard211','validate_guard','stats211','verify211']:
        print(item,new,flush=True)
        with (new/(item+'.stdout.log')).open('w',encoding='utf-8') as f:
            subprocess.run([sys.executable,'-B','-u',str(root/(item+'.py'))],cwd=root.parent,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
