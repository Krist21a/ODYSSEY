"""Copy only the checked film, never overwrite existing work."""
from pathlib import Path
import json,hashlib,shutil,sys
src=Path(__file__).resolve().parent
base=src.parents[1]
assert src==Path(r'D:\工程仿真实践作业\_ODY_P17\training\p215')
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
    for k in ['training/p214/run/take.npz','training/p214/video/Switch_Dex.mp4']:
        deps[k]=sha(base/k)
    diff=[]
    for k,h in deps.items():
        p=orig/k
        assert p.resolve()==orig.resolve()/k and p.resolve().is_relative_to(orig.resolve())
        if not p.is_file() or sha(p)!=h:diff.append(k)
    print('Checked dependencies',len(deps),'differences',diff,flush=True)
    assert not diff
def copy():
    for n in ('Contact215','Macro215','DFQ_AB','DFQ'):
        q=read(src/'video'/(n+('.qc' if '215' in n else '')+'.json'))
        assert q['sha256']==sha(src/'video'/(n+'.mp4'))
    assert len(read(src/'clean/sensitivity.json'))==32 and read(src/'bake.json')['frames']==261
    assert read(src/'clean/verified.json')['sha256']==sha(src/'clean/final.npz')==read(src/'video/DFQ_AB.json')['new']
    files=set()
    scripts='hand215 approach calib task215 motion215 fit215 train215 envelop contact215 record215 release215 fine215 generalize verify215 audit215 compare215 export215 cinema215 cut215 thigh215 transfer offset align215 dfq_fit publish'.split()
    for pat in [k+'.py' for k in scripts]+['README.md','DFQ/*','DFQ/meshes/*','fit/*','Switch_DFQ.blend','bake.json','poses.npz','prefix.npz','calib.json','run/grip*','run/envelop*','run/map.npz','run/targets.npy','run/reach.npz','run/learn.npz','thigh/*.json','thigh/*.npz','clean/*.json','clean/*.npz','clean/targets.npy','clean/train.log','checks/README.md','checks/protocol.json','checks/p214/*','checks/take/*','checks/final/*','video/README.md','video/Contact215*','video/Macro215*','video/DFQ*']:
        for p in src.glob(pat):
            if not p.is_file() or 'preview' in p.name or p.name.startswith(('test.','pilot.')):continue
            assert p.resolve().is_relative_to(src)
            files.add(p.relative_to(src).as_posix())
    assert {'README.md','clean/final.npz','checks/final/summary.json','video/DFQ_AB.mp4','Switch_DFQ.blend','DFQ/g1.urdf','DFQ/LICENSE'}<=files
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
