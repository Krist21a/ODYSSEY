"""Reproduce selected branch controls and regenerate their local scratch NPZ files."""
from tune import *
def main():
    for stage,j in [('dev',2),('tune',0),('tune',1),('fix',0)]:
        ref=read(O203/(stage+'.json'))[j]
        c=next(c for c in read(RUN/'cases.json')['train' if stage=='dev' else 'tune'] if c['seed']==ref['seed'])
        r=trial((c,j,ref['opt'],stage))
        assert r['hash']==ref['hash']
        print(stage,j,r['hash'],flush=True)
if __name__=='__main__':main()
