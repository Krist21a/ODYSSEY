"""Copy only the checked film, never overwrite existing work."""
from pathlib import Path
import json,hashlib,shutil,sys
src=Path(__file__).resolve().parent
base=src.parents[1]
assert src==Path(r'D:\工程仿真实践作业\_ODY_P17\training\p214')
orig=base.parent/'27_ODYSSEY'
assert orig.resolve(strict=True)==Path(r'F:\工程仿真实践作业\27_ODYSSEY')
dest=orig/'training'/src.name
assert dest.resolve()==orig.resolve()/'training'/src.name
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text('utf8'))
def check():
    deps=read(base/'films/AfterTwelveYears_II/actor.json')['dependencies']
    for name in ('take.npz','AfterTwelveYears.blend','Switchgear.mp4','layout.json','plan.json'):
        k='films/AfterTwelveYears_II/'+name
        deps[k]=sha(base/k)
    diff=[]
    for k,h in deps.items():
        p=orig/k
        assert p.resolve()==orig.resolve()/k and p.resolve().is_relative_to(orig.resolve())
        if not p.is_file() or sha(p)!=h:diff.append(k)
    print('Checked dependencies',len(deps),'differences',diff,flush=True)
    assert not diff
def copy():
    for n in ('Contact214','Macro214','Fingers214','Joint214','Switch_AB','Switch_Dex'):
        q=read(src/'video'/(n+('.qc' if '214' in n else '')+'.json'))
        assert q['sha256']==sha(src/'video'/(n+'.mp4'))
    assert len(read(src/'run/holdout.json'))==32 and read(src/'bake.json')['frames']==261
    assert read(src/'run/repro.json')['take']==sha(src/'run/take.npz')
    files=set()
    for pat in ['*.py','README.md','Switch_Dex.blend','bake.json','poses.npz','match.npz','match.json','run/*','checks/README.md','checks/protocol.json','checks/fixed/*','checks/take/*','checks/nogate/*','checks/held_11/*','digits/*','video/*']:
        for p in src.glob(pat):
            if not p.is_file() or p.name in ('first.py','lab.py','capture.py','search.py','fine.py','repeat.npz','repeat.json','draft.npz'):continue
            assert p.resolve().is_relative_to(src)
            files.add(p.relative_to(src).as_posix())
    assert {'README.md','run/take.npz','checks/take/summary.json','video/Switch_AB.mp4'}<=files
    result={k:sha(src/k) for k in sorted(files)}
    manifest=src/'SHA256.json'
    manifest.write_text(json.dumps(result,indent=1,ensure_ascii=False),encoding='utf8')
    result['SHA256.json']=sha(manifest)
    for k,h in result.items():
        p=dest/k
        assert p.resolve()==dest.resolve()/k and p.resolve().is_relative_to(dest.resolve())
        if p.exists():assert p.is_file() and sha(p)==h,('Conflict',k)
    copied=0
    for k,h in result.items():
        p=dest/k
        if p.exists():continue
        p.parent.mkdir(parents=True,exist_ok=True)
        with (src/k).open('rb') as a,p.open('xb') as b:shutil.copyfileobj(a,b,1024*1024)
        copied+=1
    for k,h in result.items():assert sha(dest/k)==h,k
    print('Added',copied,'verified',len(result),'total bytes',sum((dest/k).stat().st_size for k in result),'to',dest)
if __name__=='__main__':
    check()
    if sys.argv[1:]==['--copy']:copy()
