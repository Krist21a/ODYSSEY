from pathlib import Path
import sys,json,hashlib,shutil
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
D=Path(__file__).resolve().parent;T=D.parent;R=T.parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inputs():
    with ZipFile(R/'ASTERIA_G1_P207_P213.zip') as z:
        man=json.loads(z.read('SHA256.json'))
    dep={}
    for name,h in man.items():
        if name.startswith('training/p213/'):continue
        if name.startswith('training/p207/') and not (name.endswith('.py') or name in ['training/p207/run/frozen.npz','training/p207/run/match0.npz','training/p207/teacher/gait.npz','training/p207/teacher/README.md']):continue
        p=R/name;assert sha(p)==h,name
        dep[name]=h
    (D/'dependencies.json').write_text(json.dumps(dep,indent=1),encoding='utf8')
    return dep
def fresh():
    for p in D.rglob('*'):
        if not p.is_file() or set(p.parts)&{'scratch','smoke','__pycache__','temp','cache'}:continue
        if p.name.startswith(('layout','Stride','tmp_')) or '.working.' in p.name or p.suffix in ['.bak','.tmp','.pyc']:continue
        if p.parent==D/'run' and p.suffix=='.npz' and p.stem not in ('first','Balance','New','NoBrake','NoStyle','NoUpdate'):continue
        yield p
def main():
    dep=inputs()
    if '--inputs' in sys.argv:print(len(dep));return
    files={k:R/k for k in dep}
    files.update({p.relative_to(R).as_posix():p for p in fresh()})
    if '--smoke' in sys.argv:
        for key,p in files.items():
            if key.startswith('training/p208/') and not (key.endswith('.py') or key.endswith('.json') or key.endswith('weights.npz') or p.stem in ('New','Balance','2188005_New','2188000_New','2188000_Balance')):continue
            copy=D/'smoke'/key;copy.parent.mkdir(exist_ok=True,parents=True)
            if not copy.exists() or sha(copy)!=sha(p):shutil.copyfile(p,copy)
        return
    for x in ['README.md','run/verified.json','run/report.json','screen/Main.mp4','screen/Limits.mp4','screen/Rescue.mp4']:assert 'training/p208/'+x in files,x
    dest=R/'ASTERIA_G1_P208.zip';checks={}
    with ZipFile(dest,'x',allowZip64=True) as z:
        for key,p in sorted(files.items()):
            checks[key]=sha(p);z.write(p,key,compress_type=ZIP_STORED if p.suffix in ('.npz','.mp4','.jpg') else ZIP_DEFLATED)
        z.writestr('SHA256.json',json.dumps(checks,indent=2),compress_type=ZIP_DEFLATED)
    with ZipFile(dest) as z:
        assert len(z.namelist())==len(checks)+1 and json.loads(z.read('SHA256.json'))==checks
        for n,digest in checks.items():assert hashlib.sha256(z.read(n)).hexdigest()==digest
    print(len(checks),dest.stat().st_size,sha(dest))
if __name__=='__main__':main()
