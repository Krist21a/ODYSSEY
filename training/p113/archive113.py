"""Package P1.13 with the exact local G1 and the P1.6 dependencies, without overwriting a previous archive."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile,ZIP_STORED,ZIP_DEFLATED
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=['training/g1_env.py','training/test_env.py','training/p16/move.py','training/p16/cadence.py',
      'training/p16/run/turn/best.npy','training/p16/run/stride/best.npy','ASTERIA/assets/sources.json']
BASE += ['training/p17/'+f for f in ('lab.py','reflex.py','mixed.py','field.py','scores.py','viewer17.py','run/mixed/best.npy','run/joint/best.npy')]
def files():
    for name in BASE:yield ROOT/name
    for p in sorted((ROOT/'ASTERIA/assets/unitree_g1').rglob('*')):
        if p.is_file():yield p
    dep=ROOT/'training/p17e'
    for name in ['cinema.py','interactive.py','cinema_stage.py','sim17e.py','local.py','measures.py','protocol.py',
                 'policy17e.py','guard.py','stopper.py','stoptrim.py','combo.py','observer.py','flow.py','rhythm.py',
                 'run/policies/selected.npz','run/combo/best.npy','run/guard/best.npy','run/flow/best.npy',
                 'run/dev/first/flow.npy','run/observer/weights.npy','work_stop/stage1/best.npy','work_stop/best.npy',
                 'work_stop/trim.npy','work_rhythm/best.npy']:
        yield dep/name
    prev=ROOT/'training/p18'
    for p in sorted(prev.glob('*.py')):yield p
    for folder in ('rawhuman','source/g1moves','run/fit'):
        for p in sorted((prev/folder).glob('*')):
            if p.is_file():yield p
    for name in ['run/chosen.npy','work_bridge/best.npy','run/eval/episodes.json','run/eval/traces/1790006_p17e.npz','run/eval/traces/1790006_actor18.npz']:
        yield prev/name
    old=ROOT/'training/p19'
    for p in sorted(old.glob('*.py')):yield p
    for p in sorted((old/'human').glob('*.py')):yield p
    for name in ['run/target.npy','run/strideA/best.npy','run/chosen.npy','run/final.npz','run/policy.npz',
                 'run/reflex/best.npy','work_coord/best.npy','run/eval/specs.json','run/eval/episodes.json',
                 'run/safety/choice.json','human/README.md','human/walk_fit.npz']:
        yield old/name
    prev=ROOT/'training/p110'
    for p in sorted(prev.glob('*.py')): yield p
    for p in sorted((prev/'diagnostics').glob('*')):
        if p.is_file() and p.suffix in ('.py','.md'):yield p
    for name in ('104_13.json','104_13.npz','104_13.bvh','run/final.npz','run/eval/episodes.json','run/eval/specs.json','run/lock.json','foot/redirect.py','foot/README.md'):
        yield prev/name
    prior=ROOT/'training/p111'
    for p in sorted(prior.glob('*.py')):yield p
    for rel in ('run/coord/state.npz','run/eval/specs.json','run/eval/stress_specs.json','run/final.npz','run/lessons.jsonl','run/student.npz','run/freeze.json'):
        yield prior/rel
    prev=ROOT/'training/p112'
    for p in sorted(prev.glob('*.py')):yield p
    for name in ('run/final.npz','run/free.npz','run/freeze.json','run/balance/state.npz','run/eval/specs.json','run/dev/specs.json',
                 'motion/transition.py','terrain/ground.py','terrain/range_step.py'):
        yield prev/name
    for sub in ['motion','terrain']:
        f=prev/sub/'__init__.py'
        if f.exists():yield f
    for p in sorted(HERE.rglob('*')):
        rel=p.relative_to(HERE).as_posix()
        if any(c in ('cache','smoke','preview','__pycache__') for c in p.relative_to(HERE).parts):continue
        if rel.startswith('run/eval/') and rel.endswith('.jsonl'):continue
        if rel in ('run/eval/poses.npz','run/eval/progress.jsonl','run/eval/episodes.jsonl','run/eval/variants.jsonl'):continue
        if p.suffix in ('.pyc','.tmp','.blend1') or p.name=='new.npz':continue
        if p.is_file():yield p

def archive():
    dst=ROOT/'ASTERIA_G1_P113.zip'
    specs=json.loads((ROOT/'ASTERIA/assets/sources.json').read_text(encoding='utf8'))
    for rel,hashcode in specs['sha256'].items():
        asset=ROOT/'ASTERIA/assets/unitree_g1'/rel
        assert sha256(asset.read_bytes()).hexdigest()==hashcode,asset
    manifest={}
    with ZipFile(dst,'x',allowZip64=True) as z:
        for p in files():
            name=p.relative_to(ROOT).as_posix()
            data=p.read_bytes()
            typ=ZIP_STORED if p.suffix.lower() in {'.blend','.png','.mp4','.npz'} else ZIP_DEFLATED
            assert name not in manifest
            manifest[name]=sha256(data).hexdigest()
            z.writestr(name,data,compress_type=typ)
        z.writestr('SHA256.json',json.dumps(manifest,sort_keys=True,indent=2),compress_type=ZIP_DEFLATED)
    with ZipFile(dst) as z:
        assert json.loads(z.read('SHA256.json'))==manifest
        assert len(z.namelist())==len(manifest)+1
        for name,expected in manifest.items():
            assert sha256(z.read(name)).hexdigest()==expected,name
    print('Verified',len(manifest),'files,',dst.stat().st_size,'bytes,',sha256(dst.read_bytes()).hexdigest())
if __name__=='__main__':archive()
