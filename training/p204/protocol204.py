from base204 import *
def old(c):
    dest=R4/'traces'/f"{c['seed']}_P203.npz"
    if dest.exists():return json.loads(str(np.load(dest)['result']))
    return run203(c,policy(),dest=dest)
def protocol():
    return dict(train=[scenario(i,'regular') for i in range(2140100,2140112)],validation=[scenario(i,'regular') for i in range(2141100,2141106)],
      test=[scenario(i,'regular') for i in range(2144100,2144200)],seed=[20401,20402,20403],paired=16,ablation=['P203','plan','mocap','P204'],
      extended=[dict(scenario(2145100+i,'regular'),dist=x,request=v) for i,(x,v) in enumerate([(4,.43),(4,.43),(8,.43),(8,.43),(20,.43),(20,.43),(4,.6),(4,.8)])],
      metrics='All 100: continuous success; first 16: paired, speed matched if |delta| <= .015 m/s. Extended transfer separate, high speed measured independently. No test-based model selection.',prior=sha(Z/'frozen.npz'))
if __name__=='__main__':
    cfg=protocol();put(R4/'protocol.json',cfg)
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(old,cfg['test'][:16]):print('baseline',r['seed'],r['steps'],flush=True)
