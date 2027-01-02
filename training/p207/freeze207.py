from eval207 import *
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    # Deploy the unscaled fused actor. No duration tuning on the holdout.
    a=load('joint2');parent=load('main/best')
    assert a['B'].shape[1]==29 and a['W'].shape[0]==174
    np.savez(R/'frozen.npz',**a)
    def gen(start,d):
        old=data(R/'baseline_long.json') if d==20 else []
        return old+[case(i,.405,d) for i in range(start+len(old),start+100)]
    cfg=dict(dev=[2172010,2172021,2172200,2172223,2172500,2172519],primary='joint2',timing_multiplier=1.,initial='bc',ppo_epoch=int(parent['epoch']),offline='agg3',mix=.5,input=174,output=29,independent=True,assistance=0.,
        dependencies={str(p.relative_to(D)):sha(p) for p in [D/'core207.py',D/'eval207.py',D/'fuse207.py',R/'main/best.npz',R/'agg3.npz',R/'frozen.npz']})
    put(R/'choice.json',cfg)
    put(R/'regular.json',gen(2178100,4));put(R/'long.json',gen(2177100,20))
    print(cfg,flush=True)
    run('frozen','PPO',data(R/'baseline_cases.json'),6)
    run('frozen','PPO',data(R/'regular.json'),9)
    run('frozen','PPO',data(R/'long.json'),11)
