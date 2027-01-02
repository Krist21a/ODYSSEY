"""Freeze on development cases. No held-out records are consulted by this program."""
from select208 import *
def pick():
    dev=data(O/'distance20.json')+data(O/'checktube20.json')
    def rank(r):
        s=r['spec']
        return (r['fall']==0,r['success'],r['strict']>=11,round(8*r['gap']+2.5*r['score_style']-.004*abs(110-r['spm'])-8*abs(.413-r['cruise'])-r['terminal_sway'],5))
    chosen=max(dev,key=rank)
    spec=chosen['spec'];epoch=spec['epoch']
    variants={'New':spec,'NoBrake':dict(spec,mode=0),'NoStyle':dict(spec,folder='nostyle'),'NoUpdate':dict(spec,epoch=0)}
    assert epoch<=36
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    for tag,params in variants.items():
        publish(tag,**params)
    payload=dict(chosen=chosen['tag'],dev=[dict(tag=r['tag'],rank=rank(r)) for r in dev],variants=variants,hashes={tag:sha(O/(tag+'.npz')) for tag in variants},
        references={str(p.relative_to(T)):sha(p) for p in [D8/'style/weights.npz',D8/'motor208.py',D8/'brake/brake208.py',D8/'train208.py',D8/'eval208.py',D/'run/match0.npz',D/'run/frozen.npz',D/'ppo207.py',D/'core207.py',D/'teacher/gait.npz',T.parent/'ASTERIA/assets/unitree_g1/g1.xml'] if p.is_relative_to(T)},
        protocol={k:testset(k) for k in ['short','long','stop','speeds']})
    put(O/'frozen.json',payload);print(chosen['tag'],payload['dev'])
if __name__=='__main__':pick()
