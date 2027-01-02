"""Compact self-contained release with upstream controller dependencies."""
from pathlib import Path
import sys,json,hashlib,shutil
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
NEW=Path(__file__).resolve().parent;P=NEW.parent/'p201';T=P.parent;R=T.parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def payload():
    old=T/'p115/run/eval/inputs113.json'
    yield old
    for rel,code in json.loads(old.read_text('utf8')).items():
        assert sha(R/rel)==code
        yield R/rel
    for rel in ['p115/pace.py','p115/walk.py','p115/advance.py','p115/run/teacher.npz','p115/run/frozen.npz','p115/run/advance_winner.npz',
        'p19/film_data.py','p116/cabinet.py','p20/arm/audit.py','p20/arm/servo.py','p20/arm/kinematic.py','p20/cases.py','p20/assess.py','p20/session.py','p20/walk20.py','p20/learn.py','p20/extension.py','p20/film/take.json','p20/run/cases.json','p20/run/fit/frozen.npz']:
        yield T/rel
    yield R/'ASTERIA/assets/sources.json'
    for p in (T/'p18/rawhuman').iterdir():
        if p.is_file() and (p.stem in ['08_04','16_33','07_04','07_05'] or p.suffix in ('.md','.json','.txt','.py')):yield p
    for p in [*P.glob("*.py"),*P.glob("human/18*"),P/"run/fit/selected.npz",P/"run/plan.json",P/"run/release/movie.json",P/"run/release/movie.npz",P/"run/release/traces/2016010_P20.npz"]:
        if not p.is_file():continue
        rel=p.relative_to(P)
        if set(rel.parts)&{'smoke','__pycache__'}:continue
        if p.name.startswith(('test','pilot','69_')) or p.suffix in ('.tmp','.part','.pyc'):continue
        yield p
    for rel in ['hold202.py','motor202.py','run/selected.npz','stance/calibration.json','stance/movie.npz','stance/movie.json','lab/force.py','lab/metrics.py','lab/run.py','lab/report.py','film/make.py','stance/film/release.json']:
        yield T/'p202'/rel
    for p in NEW.rglob('*'):
        if not p.is_file():continue
        rel=p.relative_to(NEW)
        if set(rel.parts)&{'smoke','__pycache__','cache','preview','scratch','draft'}:continue
        if p.name!='test_signals.js' and p.name.startswith(('test_','pilot_','grf_','probe','working.','temp_')) or p.suffix in ('.tmp','.part','.pyc','.log','.bak','.sqlite','.sqlite-journal'):continue
        if rel.parts[0]=='reach' and p.suffix not in ('.py','.json','.md'):continue
        if p.name.startswith(('diag','grid','probe','temp','working')) or 'partial' in rel.parts or 'test' in rel.parts and rel.parts[0]=='film':continue
        yield p
def run():
    files={p.relative_to(R).as_posix():p for p in payload()}
    for k,p in files.items():assert p.is_file() and p.resolve().is_relative_to(R),k
    if '--smoke' in sys.argv:
        for key,p in files.items():
            q=NEW/'smoke'/key
            q.parent.mkdir(exist_ok=True,parents=True)
            if not q.exists() or sha(q)!=sha(p):shutil.copyfile(p,q)
        print(len(files));return
    dest=R/'ASTERIA_G1_P203.zip'
    assert 'training/p203/README.md' in files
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
