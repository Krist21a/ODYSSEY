"""Archive the checked run, G1, its license, and the historical control references."""
from pathlib import Path
import hashlib,json,zipfile
import re
P=Path(__file__).resolve().parent
T=P.parent
ROOT=T.parent
A=ROOT/'ASTERIA/assets'
RUN=T/'runs/trial'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    out=ROOT/'ASTERIA_G1_P16.zip'
    files=[T/name for name in ['evaluate.py','replay.py','test_env.py','ppo.py','rollout_worker.py','g1_env.py']]
    for folder in [P,A/'unitree_g1']:
        files.extend(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                     and p.suffix not in ('.blend1','.tmp') and p.name not in ('stage.png','draft.png'))
    files.extend([A/'sources.json',RUN/'latest.npz',RUN/'config.json'])
    for j in range(24):
        for tag in ('fixed','trained'):
            files.append(RUN/'eval/traces'/f'g9.81_{900000+j}_{tag}.npz')
    for path,expected in json.loads((A/'sources.json').read_text())['sha256'].items():
        assert sha(A/'unitree_g1'/path)==expected
    for cfg in (P/'run').glob('*/config.json'):
        for src,expected in json.loads(cfg.read_text())['hashes'].items():
            path=next(d/src for d in [P,T,A/'unitree_g1'] if (d/src).is_file())
            assert sha(path)==expected,path
    files=sorted(set(files))
    for ref in re.findall(r'\]\(([^)]+)\)',(P/'README.md').read_text(encoding='utf8')):
        assert (P/ref).resolve() in files,ref
    manifest={}
    with zipfile.ZipFile(out,'x') as z:
        for p in files:
            tag=p.resolve().relative_to(ROOT).as_posix()
            manifest[tag]=sha(p)
            method=zipfile.ZIP_STORED if p.suffix in ('.npz','.png','.mp4','.blend') else zipfile.ZIP_DEFLATED
            z.write(p,tag,compress_type=method)
        z.writestr('SHA256.json',json.dumps(manifest,indent=1))
    with zipfile.ZipFile(out) as z:
        assert len([n for n in z.namelist() if n.startswith('training/p16/run/eval/traces/')])==1360
        assert json.loads(z.read('SHA256.json'))==manifest
        for path,h in manifest.items():assert hashlib.sha256(z.read(path)).hexdigest()==h,path
    print('Verified',len(files),'files',out.stat().st_size,sha(out))
if __name__=='__main__':main()
