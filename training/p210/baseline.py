from dataset import *
def evaluate(z):
    c,method=z
    p=R/'legacy'/f"{c['seed']}_{c['condition']}_{method}.json"
    if not p.exists():
        r=legacy(c,method)
        put(p,dict(case=c,method=method,result=r))
    return p.name
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument('--jobs',type=int,default=5);a.add_argument('--n',type=int,default=20)
    a.add_argument('--start',type=int,default=0)
    a=a.parse_args()
    (R/'legacy').mkdir(exist_ok=True)
    jobs=[(c,m) for c in cases('test') if 2510300+a.start<=c['seed']<2510300+a.n for m in ['P203','slow']]
    with ProcessPoolExecutor(a.jobs) as ex:
        for i,x in enumerate(ex.map(evaluate,jobs)):
            if i%2==1:
                with open(R/'legacy.log','a') as f:print(i+1,x,file=f)
                if i%14==13:print(i+1,x,flush=True)
