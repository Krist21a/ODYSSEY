"""Read-only P1.13 main / transfer replication, including upstream policy locks.
Optionally record local inputs read during this run to p115/run/eval/inputs113.json.
"""
import hashlib,json,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
LEGACY=ROOT/'training/p113'
OUT=BASE/'run/eval/inputs113.json'
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main(record):
    used={Path(__file__).resolve()}
    def audit(event,args):
        if event!='open' or not isinstance(args[0],str):return
        p=Path(args[0])
        if p.suffix.lower() in ('.pyc','.pyd','.dll') or '__pycache__' in p.parts:return
        p=p.resolve()
        if p.is_relative_to(ROOT) and p.is_file():used.add(p)
    if record:sys.addaudithook(audit)
    else:
        manifest=json.loads(OUT.read_text(encoding='utf8'))
        for name,sha in manifest.items():assert digest(ROOT/name)==sha,name
    sys.path.insert(0,str(LEGACY))
    from freeze113 import verify,load,T13
    from weight13.study import run,summary
    verify()
    policy=LEGACY/'weight13'
    lock=load(policy/'choice.json')
    expected=load(policy/'validation.json')
    assert digest(T13/'frozen.npz')==lock['base_sha']
    assert digest(policy/'transfer.py')==lock['code_sha']
    assert digest(policy/'choice.json')==expected['choice_sha']
    targets={(r['id'],r['seed']):r['hash'] for r in expected['rows']}
    assert len(targets)==24
    for i,params in enumerate([None,lock['params']]):
        rows=[]
        for seed in range(9760000,9760012):
            result=run((seed,i,params))
            assert result['hash']==targets[i,seed],(i,seed)
            rows.append(result)
        print('main' if i==0 else 'transfer',len(rows),'identical hashes',summary(rows),flush=True)
    if record:
        manifest={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(used)}
        OUT.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
    print('24/24 paired rollouts checked, local dependencies',len(manifest))
if __name__=='__main__':main('--inputs' in sys.argv)
