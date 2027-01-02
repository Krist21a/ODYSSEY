"""Make a self-contained offline playback package. The film cache and prior comparison films are excluded."""
from pathlib import Path
import hashlib, json, sys, shutil
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
HOME=Path(__file__).resolve().parents[1]
TRAIN=HOME.parent
ROOT=TRAIN.parent
sys.path.insert(0,str(TRAIN/'p113'))
import archive113
def payload():
    prior=json.loads((HOME/'source/manifest.json').read_text('utf8'))
    traces={c['trace'] for c in prior['cuts']}
    needed={'p113/run/lock.json','p113/run/eval/reproduction.json','p113/weight13/validation.json',
            'p113/weight13/choice.json','p113/film/transfer/episodes.json','p113/run/eval/episodes.json',
            'p113/run/reference.npz','p113/run/frozen.npz','p112/run/freeze.json','p111/run/freeze.json',
            'p110/run/lock.json','p19/run/safety/choice.json','p111/run/lessons.jsonl'}
    for name in ('Receiver','Solitude','Station'):
        yield ROOT/'ASTERIA'/'blender'/(name+'.blend')
    for p in archive113.files():
        if p.is_relative_to(ROOT/'ASTERIA'):
            yield p;continue
        rel=p.relative_to(TRAIN).as_posix()
        if rel in traces or rel in needed or p.name.endswith('specs.json'):
            yield p;continue
        if p.suffix=='.py':
            if rel.startswith(('p113/film/','p113/diagnostics/')):continue
            yield p;continue
        if p.suffix in {'.npz','.npy'} and '/traces/' not in rel and not rel.startswith(('p18/rawhuman/','p18/source/','p113/film/')):
            yield p
    for p in sorted(HOME.rglob('*')):
        if not p.is_file():continue
        r=p.relative_to(HOME)
        if r.as_posix() in ('shot/preview/0309.json','shot/preview/0332.json','shot/preview/0419.json'):
            yield p;continue
        if set(r.parts)&{'__pycache__','preview','frames','raw','smoke','scratch','proofs'}:continue
        if p.suffix in {'.pyc','.blend1','.tmp','.part'} or p.name.startswith(('test_','lastshift.staging')):continue
        if p.name in {'floor.py','inventory.py','observatory.py','rig_meta.py','raw_sample.json','qa.jpg'}:continue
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
    dest=HOME/'shot/smoke'
    files=packed()
    for rel,p in files.items():
        q=dest/rel
        if q.exists() and digest(q)==digest(p):continue
        q.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,q)
    print('Clean playback inputs',len(files),'files in',dest,flush=True)
def archive():
    files=packed()
    paths=['post/ASTERIA_LastShift.mp4','post/reference.npz','post/cover.png','post/master.json','post/LastShift.wav','README.md','shot/playback_check.json','source/physical_check.json']
    assert all('training/p114/'+p in files for p in paths)
    dst=ROOT/'ASTERIA_G1_P114.zip'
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
