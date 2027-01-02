"""Check the exact packaged code with neither a parent checkout nor imported local modules."""
from archive18 import *
import sys,subprocess,tempfile,shutil
def run(tmp):
    # The import path starts at the temporary copy, never at the staging checkout.
    runpy="import sys;sys.path.insert(0,r'"+str(tmp/'training/p18')+"');"
    runpy+="from evaluate18 import *;import cinema,interactive,bake18;from check18 import *;"
    runpy+="item=load(EVAL/'movie.json')['cases'][0];"
    runpy+="s=next(s for g,s in heldout_actions() if s['seed']==item['seed']);"
    runpy+="r=experiment(('open',s,'actor18',False));"
    runpy+="e=next(x for x in load(EVAL/'episodes.json') if x['seed']==s['seed'] and x['method']=='actor18');"
    runpy+="assert r['states']==e['states'];print(s['seed'],r['reason'],r['pose_deg'],r['states'])"
    subprocess.run([sys.executable,'-I','-B','-c',runpy],check=True,cwd=tmp)
def main():
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='qa_18_') as name:
        tmp=Path(name)
        assert tmp.resolve().parent==ROOT
        if '--archive' in sys.argv:
            zfile=ROOT/'ASTERIA_G1_P18.zip'
            with ZipFile(zfile) as z:
                manifest=json.loads(z.read('SHA256.json'))
                for f,checksum in manifest.items():
                    assert (tmp/f).resolve().is_relative_to(tmp)
                    content=z.read(f)
                    assert sha256(content).hexdigest()==checksum
                    path=tmp/f
                    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
                print('Extracted and checked',len(manifest),'files',flush=True)
        else:
            for f in files():
                if f.suffix in ('.blend','.html','.png','.mp4'):continue
                path=tmp/f.relative_to(ROOT)
                path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,path)
        run(tmp)
if __name__=='__main__':main()
