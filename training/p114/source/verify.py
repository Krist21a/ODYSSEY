"""Physical authenticity check. Re-run all four frozen controls headlessly, including the matched no-force twin."""
from extract import OUT,TRAIN,P,read,write,sha
import sys
sys.path.insert(0,str(P))
from freeze113 import verify,run13,ground,Factory,CommandSource,summarize,fingerprint,rollout,no_push,assess,np
from weight13.transfer import Controller as Transfer
def main():
    lock=verify()
    info=read(OUT/'manifest.json')
    assert info['npz_sha256']==sha(OUT/'takes.npz')
    data=np.load(OUT/'takes.npz')
    results=[]
    for cut in info['cuts']:
        s=cut['scenario']
        assert s['g']==9.81 and s['terrain']=='flat'
        if cut['policy']=='transfer':
            with ground(s):r=rollout(s,Factory(CommandSource(Transfer(),s)))
        else:r,_=run13('p113',s)
        path=TRAIN/cut['trace']
        assert sha(path)==cut['file_sha256']
        assert fingerprint(r)==cut['motion_sha256']
        assert summarize(r)['precise']==1 and not r.fall
        a=cut['first'];b=cut['last']+1;sl=slice(a,b)
        k=np.arange(cut['first_tick'],cut['last_tick']+1,2)
        np.testing.assert_array_equal(data['tick'][sl],k)
        np.testing.assert_allclose(data['time'][sl],.02*k,atol=1.e-14)
        for field,src in (('qpos','q'),('qvel','u'),('ctrl','ctrl'),('contact','ct'),('feet','ft'),('push','force'),('com','com'),('cue','cues'),('cmd','cmd')):
            np.testing.assert_array_equal(data[field][sl],getattr(r,src)[k])
        out=dict(shot=cut['shot'],seed=int(s['seed']),policy=cut['policy'],fingerprint=fingerprint(r),recorded_states=r.n+1,sampled=len(k),precise=True)
        if s['pulses']:
            u,_=run13('p113',no_push(s))
            diag=assess(r,u)
            old=cut['full_episode']
            for field in ['step_t','step_foot','step_adjusted','step_world_cm','step_delay_s','recovery_s','step_resumed']:
                assert diag[field]==old[field],field
            twin=next(x for x in read(P/'run/eval/episodes.json') if x['family']=='p113' and x['seed']==s['seed'])
            assert fingerprint(u)==twin['twin_hash']
            out.update(twin=fingerprint(u),right_touchdown_s=(a*.04+(diag['step_t']-k[0])*.02),
                 push_s=a*.04+(s['pulses'][0][0]-k[0])*.02,step_cm=diag['step_world_cm'])
            print('No-force pair OK',out['push_s'],out['right_touchdown_s'],out['step_cm'])
        print(out['shot'],r.n+1,'states reproduced',out['sampled'],'sampled')
        results.append(out)
    write(OUT/'physical_check.json',dict(lock=lock['selected'],takes_sha256=sha(OUT/'takes.npz'),checks=results))
if __name__=='__main__':main()
