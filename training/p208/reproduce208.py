"""Verify exact replays or retrain into a new directory, without overwriting archived experiments."""
from pathlib import Path
import hashlib,json,sys,os,datetime,subprocess,shutil
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
d=Path(__file__).resolve().parent;t=d.parent;project=t.parent
def sha(path):
    with path.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def invoke(tr,args):
    print(args,flush=True)
    subprocess.run([sys.executable,'-B','-u',*args.split()],cwd=tr,check=True)
def check():
    from eval208 import deterministic,np,data
    cfg=data(d/'run/frozen.json')
    for key,h in cfg['references'].items():assert sha(t/key)==h,key
    for tag,h in cfg['hashes'].items():
        if (d/'run'/(tag+'.npz')).is_file():assert sha(d/'run'/(tag+'.npz'))==h
    assert sha(d/'run/Balance.npz')==data(d/'run/secondary.json')['sha256']
    for tag,i in [('New',2188005),('New',2188000),('Balance',2188000)]:
        with np.load(d/'traces'/f'{i}_{tag}.npz') as z:
            ref=json.loads(str(z['result']))
            row=deterministic(json.loads(str(z['scenario'])),tag)
            assert row['hash']==ref['hash'] and row['success']==ref['success']
            print(i,tag,row['success'],row['hash'])
def rerun(deps):
    dest=project/('repeat208_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'));dest.mkdir()
    tr=dest/'training';(tr/'p208/run').mkdir(parents=True)
    names=list(deps)+[p.relative_to(project).as_posix() for p in d.rglob('*.py') if not set(p.parts)&{'smoke','temp','__pycache__'}]
    for file in names:
        target=dest/file;target.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(project/file,target)
    stages=['style/cycles.py','style/train_style.py','motor208.py','search208.py stride .419 24 10 1','screening.py',
        'train208.py main 48 20852 1 12','train208.py nostyle 36 20852 0 12','select208.py focus','expand208.py 11',
        'precision208.py','finalists.py distance 6','finalists.py checktube 10','freeze208.py',
        'eval208.py New short 10','eval208.py New long 11','eval208.py New speeds 10','eval208.py New stop 11',
        'ablate208.py','confirm208.py dev','confirm208.py reserved','eval208.py Balance short 10','eval208.py Balance speeds 10',
        'cross208.py','summary208.py','verify208.py']
    for args in stages:invoke(tr,'p208/'+args)
    print(dest)
if __name__=='__main__':
    deps=json.loads((d/'dependencies.json').read_text(encoding='utf8'))
    for file,h in deps.items():assert sha(project/file)==h,file
    print('Verified',len(deps),'input files')
    check()
    if '--full' in sys.argv:rerun(deps)
