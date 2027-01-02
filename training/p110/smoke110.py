"""Read back the full distributable and run the frozen policy outside the training checkout."""
from archive110 import *
import sys,subprocess,tempfile
def run(tmp):
    code="import sys;sys.path.insert(0,r'"+str(tmp/'training/p110')+"');"
    code+="from common110 import *;import fit110;from diagnostics import assess,no_push;"
    code+="from assess110 import checkseal; checkseal();"
    code+="s=next(s for g,c,s in load(TEST/'specs.json') if s['seed']==5812209);"
    code+="r=run('p110',s); h=fingerprint(r); u=run('p110',no_push(s)); m=assess(r,u);"
    code+="ref=next(x for x in load(TEST/'episodes.json') if x['seed']==s['seed'] and x['family']=='p110');"
    code+="assert h==ref['hash'] and fingerprint(u)==ref['twin_hash'] and m['step_resumed']==1;"
    code+="print(s['seed'],summarize(r)['reason'],m['step_world_cm'],h)"
    subprocess.run([sys.executable,'-B','-I','-c',code],cwd=tmp,check=True)
def main():
    with tempfile.TemporaryDirectory(prefix='qa_p110_',dir=ROOT) as folder:
        tmp=Path(folder)
        assert tmp.resolve().parent==ROOT
        if '--archive' in sys.argv:
            with ZipFile(ROOT/'ASTERIA_G1_P110.zip') as z:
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
