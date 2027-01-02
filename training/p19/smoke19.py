"""Read back the full distributable and run the frozen policy outside the training checkout."""
from archive19 import *
import sys,subprocess,tempfile
def run(tmp):
    code="import sys;sys.path.insert(0,r'"+str(tmp/'training/p19')+"');"
    code+="from evaluate19 import *;import cinema19,interactive,bake19;"
    code+="s=next(tests())[-1];r=run(('level','speed174',s,'p19'));"
    code+="old=next(x for x in load(EVAL/'episodes.json') if x['seed']==s['seed'] and x['family']=='p19');"
    code+="assert old['hash']==r['hash'];print(s['seed'],r['reason'],r['cadence'],r['hash'])"
    subprocess.run([sys.executable,'-B','-I','-c',code],cwd=tmp,check=True)
def main():
    with tempfile.TemporaryDirectory(prefix='qa_p19_',dir=ROOT) as folder:
        tmp=Path(folder)
        assert tmp.resolve().parent==ROOT
        if '--archive' in sys.argv:
            with ZipFile(ROOT/'ASTERIA_G1_P19.zip') as z:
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
if __name__=='__main__':main()
