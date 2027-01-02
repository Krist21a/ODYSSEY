"""Run from any directory. Default verification is read-only apart from a temporary simulation file.
Use --refit DIR with a non-existing directory for a clean training run."""
from pathlib import Path
import sys,subprocess,shutil,os,argparse
W=Path(__file__).resolve().parent
T=W.parent
def execute(root,*args):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1')
    for arg in args:
        env.pop('ODY_210_RUN',None)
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
        for p in [W,T/'p210']:
            for f in p.rglob('*.py'):
                if {'smoke','cache','__pycache__'}&set(f.relative_to(p).parts):continue
                dest=dst/'training'/f.relative_to(T);dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(f,dest)
            (dst/'training'/p.name/'run').mkdir(exist_ok=True)
        target=dst/'training'
        execute(target,'p204/base204.py','p204/protocol204.py','p204/teacher204.py','p204/fit204.py','p204/evaluate204.py',
              'p204/lab/eval204.py legacy diagnostic holdout extended rediagnose','p204/lab/dashboard204.py','p204/lab/verify204.py','p210/first.py','p210/base210.py','p210/cal210.py',
              'p210/dataset.py','p210/model210.py','p210/trial.py','p210/evaluate210.py','p210/baseline.py','p210/negative210.py',
              'p210/audit210.py','p210/report210.py','p210/examples.py','p210/failure210.py','p210/cross/matrix.py','p210/cross/compare.py')
    else:target=T
    execute(target,'p204/verify204.py')
    if args.films:execute(target,'p204/film/make.py','p204/film/stress.py','p210/film/make.py','p210/film/limits.py')
