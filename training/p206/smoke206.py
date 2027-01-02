from control206 import *
from p212.trial212 import run212,conditions
def smoke():
    logs={}
    for i,tag in [(2166101,'P206'),(2166101,'P205')]:
        c=scenario(i,'regular')
        r=run206(c) if tag=='P206' else balanced(c)
        assert r['hash']==json.loads(str(np.load(file6(c,tag))['result']))['hash']
        logs[tag]=dict(hash=r['hash'],success=r['success'],control=r['control'],cycle=r['cycle'])
    from validate206 import check6
    row=read(R6/'selection.json')[0]
    a=check6((row['case'],row['netseed'],row['config']))
    assert a['hash']==row['hash']
    for c in list(conditions('test'))[:5:4]:
        r=run212(c);f=T/'p212/run/test'/f"{c['seed']}_{c['condition']}.json"
        ref=read(f)['methods']['active']
        assert all(r[k]==ref[k] for k in ['power','success','peak','impulse','fall','action'])
        logs[c['condition']]={k:r[k] for k in ['success','peak','impulse','action']}
    print(logs,flush=True)
if __name__=='__main__':smoke()
