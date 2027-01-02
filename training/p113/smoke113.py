"""Restore the exact archive to an isolated directory. Verify commands, trained weights, physics and both films."""
from archive113 import *
import sys,subprocess,tempfile
def run(tmp):
    code="import sys;sys.path.insert(0,r'"+str(tmp/'training/p113')+"');"
    code+="from freeze113 import *;verify();"
    code+="s=next(s for g,c,s in load(E13/'specs.json') if s['seed']==9113019);"
    code+="r,_=run13('p113',s);h=fingerprint(r);u,_=run13('p113',no_push(s));m=assess(r,u);"
    code+="ref=next(x for x in load(E13/'episodes.json') if x['seed']==s['seed'] and x['family']=='p113');"
    code+="assert h==ref['hash'] and fingerprint(u)==ref['twin_hash'] and m['step_resumed']==1;print(s['seed'],summarize(r)['reason'],m['step_world_cm'],h)"
    subprocess.run([sys.executable,'-B','-I','-c',code],cwd=tmp,check=True)
def main():
    with tempfile.TemporaryDirectory(prefix='qa_p113_',dir=ROOT) as folder:
        tmp=Path(folder)
        assert tmp.resolve().parent==ROOT
        if '--archive' in sys.argv:
            with ZipFile(ROOT/'ASTERIA_G1_P113.zip') as z:
                manifest=json.loads(z.read('SHA256.json'))
                for f,h in manifest.items():
                    assert (tmp/f).resolve().is_relative_to(tmp)
                    value=z.read(f)
                    assert sha256(value).hexdigest()==h
                    dest=tmp/f;dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(value)
                print('Verified',len(manifest),'archived files',flush=True)
        else:
            import shutil
            for f in files():
                if f.suffix in {'.blend','.mp4','.png','.html'}:continue
                dest=tmp/f.relative_to(ROOT)
                dest.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(f,dest)
        run(tmp)
        if '--archive' in sys.argv:
            for file,opts in [('check113.py',[]),('film/cinema113.py',['--check']),('film/transfer/transfer113.py',['--check'])]:
                subprocess.run([sys.executable,'-B',str(tmp/'training/p113'/file),*opts],cwd=tmp,check=True)
if __name__=='__main__':main()
