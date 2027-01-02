from trial212 import *
if __name__=='__main__':
    z=read(D12/'test'/'2532317_friction.json')
    for method in ('active','fixed'):
        r=run212(z['case'],method=method,dest=D12/'film'/f'breech_{method}.npz')
        for k in ('peak','impulse','success','safe_success'):assert z['methods'][method][k]==r[k]
        print(method,r['peak'],r['impulse'],r['success'],r['tripped'])
