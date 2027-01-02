"""Paired release with upstream controller dependencies."""
from pathlib import Path
import sys,json,hashlib,shutil
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
NEW=Path(__file__).resolve().parent;P=NEW.parent/'p201';T=P.parent;R=T.parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def payload():
    with ZipFile(R/'ASTERIA_G1_P206_P212.zip') as z:
        upstream=json.loads(z.read('SHA256.json'))
    for name,h in upstream.items():
        p=R/name
        if name.startswith('training/p206/') and not (name.endswith('.py') or name in ['training/p206/run/frozen.npz','training/p206/run/choice.json','training/p206/run/protocol.json','training/p206/run/imit61603.npz','training/p206/run/imit61601.npz']):continue
        if name.startswith('training/p212/') and not (name.endswith('.py') or name.startswith('training/p212/run/models/') or name.startswith('training/p212/cross/src/') or name.startswith('training/p212/cross/2522600_') or name.startswith('training/p212/run/data/') or name.startswith('training/p212/run/dev/') or name.startswith('training/p212/run/calib/') or name in ['training/p212/run/protocol.json','training/p212/run/fit.json']):continue
        assert sha(p)==h,name
        yield p
    for base in (NEW,T/'p213'):
        for p in base.rglob('*'):
            if not p.is_file():continue
            rel=p.relative_to(base)
            if set(rel.parts)&{'smoke','__pycache__','cache','preview','scratch','draft','partial','startup'}:continue
            if p.name.startswith(('test_','study.','draft_')) and 'film' in rel.parts:continue
            if p.name in ('prefetch.py',) or p.suffix in ('.tmp','.part','.pyc','.bak','.sqlite','.sqlite-journal') or '.working.' in p.name:continue
            if set(rel.parts)&{'stride_dev','tempodev','match_dev'} and p.suffix=='.npz':continue
            if p.name=='dataset.npz' or p.name.startswith("tmp_") or p.name=="pilot.py":continue
            yield p
def run():
    files={p.relative_to(R).as_posix():p for p in payload()}
    if '--inputs' in sys.argv:
        x={k:sha(p) for k,p in files.items() if not k.startswith(('training/p207/','training/p213/'))}
        (NEW/'upstream.json').write_text(json.dumps(x,indent=2),encoding='utf8')
        print(len(x));return
    for k,p in files.items():assert p.is_file() and p.resolve().is_relative_to(R),k
    if '--smoke' in sys.argv:
        for key,p in files.items():
            q=NEW/'smoke'/key
            q.parent.mkdir(exist_ok=True,parents=True)
            if not q.exists() or sha(q)!=sha(p):shutil.copyfile(p,q)
        print(len(files));return
    dest=R/'ASTERIA_G1_P207_P213.zip'
    assert 'training/p207/README.md' in files and 'training/p213/README.md' in files
    checks={}
    with ZipFile(dest,'x',allowZip64=True) as z:
        for name,p in sorted(files.items()):
            checks[name]=sha(p)
            z.write(p,name,compress_type=ZIP_STORED if p.suffix in ('.npz','.mp4','.jpg') else ZIP_DEFLATED)
        z.writestr('SHA256.json',json.dumps(checks,indent=2),compress_type=ZIP_DEFLATED)
    with ZipFile(dest) as z:
        assert len(z.namelist())==len(checks)+1 and json.loads(z.read('SHA256.json'))==checks
        for n,digest in checks.items():assert hashlib.sha256(z.read(n)).hexdigest()==digest
    print(len(checks),dest.stat().st_size,sha(dest))
if __name__=='__main__':run()
