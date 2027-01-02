"""Full independent rerun. Start from training/ using the same Python as P203."""
from pathlib import Path
import sys,os,subprocess,argparse,time
def main():
    root=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=root/('repro_'+time.strftime('%Y%m%d_%H%M%S')))
    ap.add_argument('--jobs',type=int,default=5)
    opt=ap.parse_args()
    path=opt.output.resolve()
    path.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,ODY_210_RUN=str(path),PYTHONUTF8='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    for script in ('first','base210','cal210','dataset','model210','negative210','evaluate210','baseline','trial','failure210','examples','audit210','report210'):
        print('Running',script,'->',path,flush=True)
        extra=['--jobs',str(opt.jobs)] if script in ('baseline','evaluate210') else []
        with (path/(script+'.stdout.log')).open('w',encoding='utf-8') as f:
            subprocess.run([sys.executable,'-B','-u',str(root/(script+'.py')),*extra],env=env,cwd=root.parent,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(path/'RESULTS.md')
if __name__=='__main__':main()
