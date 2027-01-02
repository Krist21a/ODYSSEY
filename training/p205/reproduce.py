"""Run from any directory. Default verification is read-only apart from a temporary simulation file.
Use --refit DIR with a non-existing directory for a clean training run."""
from pathlib import Path
import sys,subprocess,shutil,os,argparse
W=Path(__file__).resolve().parent
T=W.parent
def execute(root,*args):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1')
    for arg in args:
        env.pop('ODY_210_RUN',None);env.pop('ODY_211_RUN',None)
        print(arg,flush=True)
        subprocess.run([sys.executable,'-B','-u',*arg.split()],cwd=root,env=env,check=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--refit',type=Path);ap.add_argument('--films',action='store_true')
    args=ap.parse_args()
    if args.films and not args.refit:ap.error('--films requires a separate --refit DIR to preserve originals')
    if args.refit:
        import json
        dst=args.refit.resolve();dst.mkdir(parents=True,exist_ok=False)
        sources=json.loads((W/'upstream.json').read_text('utf8'))
        import hashlib
        for file,h in sources.items():
            src=T.parent/file
            assert hashlib.sha256(src.read_bytes()).hexdigest()==h
            dest=dst/file;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(src,dest)
        for p in [W,T/'p211']:
            for f in p.rglob('*.py'):
                if {'smoke','cache','__pycache__'}&set(f.relative_to(p).parts):continue
                dest=dst/'training'/f.relative_to(T);dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(f,dest)
            (dst/'training'/p.name/'run').mkdir(exist_ok=True)
        target=dst/'training'
        (target/'p205/run/traces').mkdir()
        for p in ('p205','p211'):(target/p/'film/audit').mkdir(exist_ok=True)
        execute(target,*['p205/'+k+'.py' for k in ('base205','pilot','train205','ablate205','evaluate205','balance205','release205')])
        execute(target,'p205/lab/eval205.py holdout extended','p205/lab/verify205.py','p205/lab/support205.py')
        execute(target,*['p211/'+k+'.py' for k in ('common211','collect211','learn211','trial211','eval211','compare211','failure211','negative211','guard211','validate_guard','stats211','verify211')])
        execute(target,*['p211/cross/'+k+'.py' for k in ('prepare','cross','finalprep','combined','audit','taper','transferprep','endstroke','summary')])
    else:target=T
    execute(target,'p205/check205.py')
    if args.films:
        execute(target,'p205/film/make.py','p205/film/support.py','p211/film/make.py','p211/film/make.py --edge damping ood failure','p211/film/transfer.py','p211/film/transfer.py --guard','p211/film/final.py')
