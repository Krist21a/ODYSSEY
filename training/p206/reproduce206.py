"""Recompute in a fresh directory. --smoke verifies checked-in controller evidence."""
from pathlib import Path
import os,shutil,sys,datetime,subprocess,json,hashlib
here=Path(__file__).resolve().parent
root=here.parents[1];train=here.parent
def launch(cmd,folder):
    env={**os.environ,'PYTHONUTF8':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    print(folder,cmd,flush=True)
    subprocess.run([sys.executable,'-B','-u',*cmd.split()],cwd=folder,env=env,check=True)
def verify():
    for key,h in json.loads((here/'upstream.json').read_text()).items():
        with (root/key).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,key
if __name__=='__main__':
    verify()
    if '--full' not in sys.argv:launch('p206/smoke206.py',train);sys.exit()
    clone=root/('reproduction_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    clone.mkdir()
    paths=list(json.loads((here/'upstream.json').read_text()))+['training/p206/upstream.json']
    for d in (here,train/'p212'):
        paths.extend(str(p.relative_to(root)) for p in d.rglob('*.py') if not {'smoke','cache','scratch','draft','__pycache__'}&set(p.parts) and p!=here/'pilot.py')
    for rel in paths:
        dst=clone/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/rel,dst)
    folder=clone/'training';(folder/'p206/run/traces').mkdir(parents=True)
    for cmd in ['p206/base206.py','p206/imitate.py','p206/train206.py','p206/choose206.py','p206/evaluate206.py 8 work flat factor long','p206/endurance.py','p206/pace206.py','p206/factor_long.py','p206/sweep206.py','p206/reaudit.py reserve excursion']:
        launch(cmd,folder)
    for rel in ['samples212','learn212']:
        launch('p212/'+rel+'.py',folder)
    for cmd in ['p212/cross/combine.py','p212/cross/interface.py','p212/cross/report.py']:launch(cmd,folder)
    print('Saved',clone)
