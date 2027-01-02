"""Replay selected pre-scored multi-impulse episodes. No single-push diagnostics."""
from sequence111 import *
from film111 import record
def extract():
    seal()
    assert digest(BASE/'specs.json')==load(BASE/'design.json')['scenario']
    rows={(r['seed'],r['family']):r for r in load(BASE/'episodes.json')}
    specs={s['seed']:s for s in load(BASE/'specs.json')}
    path=P/'film/sequence'
    path.mkdir(exist_ok=True)
    (BASE/'traces').mkdir(exist_ok=True)
    shots=[
        dict(seed=6968100,title='三次受推，停下再起步',note='起步后受推两次，中停后重新起步，换手前探时第三次受推。三版都完成精停。整段没有重置。',view='oblique',snapshot_s=1.08,shoulder=True),
        dict(seed=6968105,title='前探、倾身、转向，继续下一步',note='P1.11 接连应对三次外力，按指令换手并完成精停。中间和左边的 G1 跌倒后保持终止帧。',view='front',snapshot_s=4.54,shoulder=True),
        dict(seed=6968112,title='第二次受推后，中停失衡',note='同样的动作顺序，冲量和地面摩擦改变。P1.11 在停步时跌倒，P1.9 与 P1.10 都完成全程并精停。',view='oblique',snapshot_s=5.94)]
    save(path/'shots.json',dict(cases=shots))
    proof=[]
    for shot in shots:
        i=shot['seed']
        for k in NAMES:
            dest=BASE/'traces'/f'{i}_{k}.npz'
            r=episode(k,specs[i],dest)
            assert fingerprint(r)==rows[i,k]['hash']
            proof.append(dict(seed=i,policy=k,sha256=digest(dest),hash=fingerprint(r),path=dest.name))
        print(i,[rows[i,k]['reason'] for k in NAMES],flush=True)
    save(BASE/'reproduction.json',proof)
if __name__=='__main__':extract()
