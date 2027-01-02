"""P2.0 release. Package cached scientific data, reproducible inputs and finished movies without render caches."""
from pathlib import Path
import hashlib,json,sys,shutil
from zipfile import ZipFile,ZIP_STORED,ZIP_DEFLATED
HOME=Path(__file__).resolve().parent
TRAIN=HOME.parent
ROOT=TRAIN.parent
sys.path.insert(0,str(TRAIN/'p113'))
import archive113
def payload():
    yield ROOT/'ASTERIA/blender/Solitude.blend'
    for p in archive113.files():
        rel=p.relative_to(ROOT).as_posix()
        if rel.startswith('training/p113/'):
            if '/traces/' in rel and '/film/transfer/' not in rel:continue
            if p.suffix not in {'.py','.json','.npz','.npy'}:continue
            if p.name=='poses.npz':continue
            if '/film/' in rel and not '/film/transfer/' in rel:continue
        yield p
    for dep in ['source/extract.py','stage/grade.py','post/cards114.py','post/cut114.py','post/grade.json']:
        yield TRAIN/'p114'/dep
    for folder in ('p115','p116','p20'):
        home=TRAIN/folder
        for p in sorted(home.rglob('*')):
            if not p.is_file():continue
            rel=p.relative_to(home)
            if 'preview' in rel.parts:
                if rel.as_posix() in ('film/preview/0302.json','film/preview/0332.json','film/preview/0352.json','film/preview/0369.json'):yield p
                continue
            if set(rel.parts)&{'__pycache__','smoke','frames','raw','scratch','cache','temp'}:continue
            if p.name in {'qa.jpg','scout.py','structures.py','test_raw.json'}:continue
            if folder=='p115' and p.name in {'profile.py','diagnosis.py','screen.py','sprint.py'}:continue
            if p.name.startswith(('firstlight.staging','check_')) or p.suffix in {'.pyc','.part','.blend1','.tmp','.log'}:continue
            yield p
def packed():
    files={p.relative_to(ROOT).as_posix():p for p in payload()}
    for k,p in files.items():
        assert p.is_file() and p.resolve().is_relative_to(ROOT),k
    return files
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def smoke():
    # Use a separate directory and no image cache, exactly as an extracted bundle would.
    dest=HOME/'smoke'
    files=packed()
    for rel,p in files.items():
        q=dest/rel
        if q.exists() and digest(q)==digest(p):continue
        q.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,q)
    print('Clean playback inputs',len(files),'files in',dest,flush=True)
def archive():
    files=packed()
    for k in ('p115/film/Gait115.mp4','p115/RESULTS.md','p115/README.md','p116/README.md','p20/README.md','p20/research/README.md',
              'p20/film/master.json','p20/film/FIRST_LIGHT.mp4','p20/film/reference.npz','p20/film/cover.png','p20/film/firstlight.wav',
              'p20/film/FirstLight.blend','p20/film/registered.json','p20/film/raw.json','p20/film/take.npz','p20/twins/Interlock.mp4',
              'p20/twins/video.json','p20/run/fit/frozen.npz','p20/run/fit/state.npz'):
        assert 'training/'+k in files,k
    dst=ROOT/'ASTERIA_G1_P20.zip'
    manifest={}
    with ZipFile(dst,'x',allowZip64=True) as z:
        for key,p in sorted(files.items()):
            data=p.read_bytes()
            manifest[key]=hashlib.sha256(data).hexdigest()
            typ=ZIP_STORED if p.suffix.lower() in {'.blend','.png','.mp4','.npz','.jpg'} else ZIP_DEFLATED
            z.writestr(key,data,compress_type=typ)
        z.writestr('SHA256.json',json.dumps(manifest,sort_keys=True,indent=2),compress_type=ZIP_DEFLATED)
    with ZipFile(dst) as z:
        assert len(z.namelist())==len(manifest)+1 and json.loads(z.read('SHA256.json'))==manifest
        for k,h in manifest.items():assert hashlib.sha256(z.read(k)).hexdigest()==h,k
    print('Verified',len(manifest),'files,',dst.stat().st_size,'bytes,',digest(dst),flush=True)
if __name__=='__main__':
    if '--smoke' in sys.argv:smoke()
    else:archive()
