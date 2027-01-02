"""Standalone release runner. Do not overwrite evaluated checkpoints."""
from pathlib import Path
import hashlib,datetime,sys,os,json,shutil,subprocess
d=Path(__file__).resolve().parent;t=d.parent;project=t.parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def invoke(cmd,cwd):
    print(cmd,flush=True)
    env={**os.environ,'PYTHONUTF8':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    subprocess.run([sys.executable,'-B','-u',*cmd.split()],cwd=cwd,env=env,check=True)
def smoke():
    from eval207 import data,deterministic,R,D,np
    for k,h in data(R/'choice.json')['dependencies'].items():assert sha(d/k)==h,k
    for source,tag,p in [('frozen','PPO',D/'traces/2176100_PPO.npz'),('match0','Mild',R/'reserve_test/2178800_match0.npz')]:
        a=np.load(p);r=deterministic(json.loads(str(a['scenario'])),source)
        assert r['hash']==json.loads(str(a['result']))['hash']
        print(tag,r['hash'],r['steps'],r['success'],flush=True)
def rebuild():
    dest=project/('experiment207_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'));dest.mkdir()
    files=list(inputs)+['training/p207/upstream.json']
    for folder in [d,t/'p213']:
        files.extend(p.relative_to(project).as_posix() for p in folder.rglob('*.py') if not set(p.parts)&{'smoke','cache','scratch','__pycache__'})
    for name in files:
        target=dest/name;target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(project/name,target)
    tr=dest/'training'
    for name in ['run','traces']:(tr/'p207'/name).mkdir(exist_ok=True)
    stages=['teacher/build.py','teacher/baseline.py','teacher/long.py','teacher/verify.py','core207.py','collect207.py','teacher/phase.py','disturb207.py','bc207.py','train207.py main 64 20751 1 12','resume207.py','train207.py nostyle 32 20751 0 12','dagger207.py','aggregate207.py','learnphase.py phase 56 20752 1 12 aggregated','fuse207.py','learnphase.py fine 32 20753 1 12 joint2','eval207.py bc BC 4','eval207.py nostyle/best NoStyle 3','freeze207.py','stress207.py','tempo207.py','stride207.py','match207.py','reserve207.py','longmatch207.py','mild207.py','learnphase.py rhythm 24 20754 1 12 match0','ablate207.py','extra_audit.py','longaudit.py','summary207.py','audit/evaluate.py --pattern 2176*.npz --folder release','matched207.py','audit/actor.py BC NoStyle PPO','audit/extended.py --jobs 6']
    for cmd in stages:invoke('p207/'+cmd,tr)
    print('Isolated copy:',dest)
if __name__=='__main__':
    inputs=json.loads((d/'upstream.json').read_text(encoding='utf8'))
    for f,h in inputs.items():assert sha(project/f)==h,f
    if '--full' in sys.argv:rebuild()
    else:smoke()
