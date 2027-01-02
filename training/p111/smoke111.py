"""Read back the full distributable and run the frozen policy outside the training checkout."""
from archive111 import *
import sys,subprocess,tempfile
def run(tmp):
    code="import sys;sys.path.insert(0,r'"+str(tmp/'training/p111')+"');"
    code+="from core111 import *;from release111 import episode;from eval111 import seal;seal();"
    code+="s=next(s for g,c,s in load(DEST/'specs.json') if s['seed']==6812253);"
    code+="r=episode('p111',s);h=fingerprint(r);u=episode('p111',no_push(s));m=assess(r,u);"
    code+="ref=next(x for x in load(DEST/'episodes.json') if x['seed']==s['seed'] and x['family']=='p111');"
    code+="assert h==ref['hash'] and fingerprint(u)==ref['twin_hash'] and m['step_resumed']==1;print(s['seed'],summarize(r)['reason'],m['step_world_cm'],h)"
    subprocess.run([sys.executable,'-B','-I','-c',code],cwd=tmp,check=True)
def main():
    with tempfile.TemporaryDirectory(prefix='qa_p111_',dir=ROOT) as folder:
        tmp=Path(folder)
        assert tmp.resolve().parent==ROOT
        if '--archive' in sys.argv:
            with ZipFile(ROOT/'ASTERIA_G1_P111.zip') as z:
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
            for file,opts in [('check111.py',[]),('film/cinema111.py',['--check']),('film/cinema111.py',['--sequence','--check'])]:
                subprocess.run([sys.executable,'-B',str(tmp/'training/p111'/file),*opts],cwd=tmp,check=True)
if __name__=='__main__':main()
